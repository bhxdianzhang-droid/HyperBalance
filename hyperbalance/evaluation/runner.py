from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from hyperbalance.config import ExperimentConfig
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient
from hyperbalance.core.sandbox import PythonSandbox
from hyperbalance.data.evaluators import evaluate_prediction
from hyperbalance.data.loader import BenchmarkSample, load_benchmark
from hyperbalance.methods import BaseMultiAgentMethod, EpisodeResult, build_method


@dataclass
class EvaluationSummary:

    method: str
    dataset: str
    ablation: Optional[str]
    adversarial_agents: int
    num_samples: int
    num_correct: int
    accuracy: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    avg_wall_clock_s: float
    avg_overhead_s: float
    avg_sparsity: float
    avg_hyperedge_size: float
    evolution_ops_by_round: Dict[str, List[float]] = field(default_factory=dict)
    training_history: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "dataset": self.dataset,
            "ablation": self.ablation,
            "adversarial_agents": self.adversarial_agents,
            "num_samples": self.num_samples,
            "num_correct": self.num_correct,
            "accuracy_pct": round(self.accuracy * 100.0, 2),
            "avg_prompt_tokens": round(self.avg_prompt_tokens, 1),
            "avg_completion_tokens": round(self.avg_completion_tokens, 1),
            "avg_total_tokens": round(self.avg_total_tokens, 1),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_wall_clock_s": round(self.avg_wall_clock_s, 3),
            "avg_overhead_s": round(self.avg_overhead_s, 4),
            "avg_sparsity": round(self.avg_sparsity, 4),
            "avg_hyperedge_size": round(self.avg_hyperedge_size, 3),
            "evolution_ops_by_round": self.evolution_ops_by_round,
            "training_history": self.training_history,
        }


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_composite_reward(ep: EpisodeResult, config: ExperimentConfig) -> float:
    r_task = 1.0 if ep.is_correct else 0.0
    tok_pen = config.topology.token_penalty_lambda1 * (ep.stats.total_tokens / config.topology.token_budget)
    num_units = float(
        ep.topology_summary.get("final_num_hyperedges")
        or ep.topology_summary.get("num_hyperedges")
        or ep.topology_summary.get("num_edges", 0)
    )
    edge_pen = config.topology.edge_penalty_lambda2 * (num_units / max(1.0, float(config.topology.num_agents)))
    return r_task - tok_pen - edge_pen


async def train_policy(
    method: BaseMultiAgentMethod,
    train_samples: List[BenchmarkSample],
    config: ExperimentConfig,
) -> List[Dict[str, float]]:
    mod = method.trainable_module()
    if mod is None or not train_samples or config.train_size <= 0:
        return []

    sandbox = PythonSandbox(timeout_s=5.0)
    optimizer = torch.optim.Adam(mod.parameters(), lr=config.lr)
    method.train_mode()
    history: List[Dict[str, float]] = []
    step_idx = 0

    for epoch in range(config.train_epochs):
        rng = random.Random(config.seed + epoch)
        shuffled = list(train_samples)
        rng.shuffle(shuffled)

        for b_start in range(0, len(shuffled), config.batch_size):
            batch = shuffled[b_start : b_start + config.batch_size]
            if not batch:
                continue

            episodes = await asyncio.gather(
                *[
                    method.solve(
                        s.question,
                        sample_id=s.sample_id,
                        entry_point=s.entry_point,
                        training=True,
                    )
                    for s in batch
                ]
            )

            rewards: List[float] = []
            correct_cnt = 0
            for s, ep in zip(batch, episodes):
                ok, pred = evaluate_prediction(
                    s.dataset,
                    ep.final_answer,
                    s.answer,
                    test_code=s.test_code,
                    entry_point=s.entry_point,
                    prompt=s.question,
                    sandbox=sandbox,
                )
                ep.is_correct = ok
                ep.extracted_prediction = pred
                ep.gold_answer = s.answer
                if ok:
                    correct_cnt += 1
                rewards.append(_compute_composite_reward(ep, config))

            r_arr = np.array(rewards, dtype=np.float32)
            if config.topology.use_group_advantage and len(r_arr) > 1:

                adv = (r_arr - r_arr.mean()) / (r_arr.std() + 1e-4)

                if float(r_arr.std()) < 1e-5:
                    adv = r_arr - 0.5
            else:
                adv = r_arr - float(r_arr.mean()) if len(r_arr) > 1 else r_arr

            pg_losses: List[torch.Tensor] = []
            aux_losses: List[torch.Tensor] = []
            for ep, a_val in zip(episodes, adv):
                if ep.log_prob is not None and ep.log_prob.requires_grad:
                    pg_losses.append(-ep.log_prob * float(a_val))
                if ep.aux_loss is not None and ep.aux_loss.requires_grad:
                    aux_losses.append(ep.aux_loss)

            if pg_losses or aux_losses:
                pg_term = torch.stack(pg_losses).mean() if pg_losses else torch.tensor(0.0, device=method.device)
                aux_term = torch.stack(aux_losses).mean() if aux_losses else torch.tensor(0.0, device=method.device)
                loss = pg_term + aux_term
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), max_norm=2.0)
                optimizer.step()
                loss_val = float(loss.detach().item())
                pg_val = float(pg_term.detach().item())
                aux_val = float(aux_term.detach().item())
            else:
                loss_val, pg_val, aux_val = 0.0, 0.0, 0.0

            step_idx += 1
            avg_sparsity = float(
                np.mean([ep.topology_summary.get("sparsity_ratio", 0.5) for ep in episodes])
            )
            history.append(
                {
                    "step": step_idx,
                    "epoch": epoch + 1,
                    "batch_acc": round(correct_cnt / len(batch), 4),
                    "mean_reward": round(float(r_arr.mean()), 4),
                    "total_loss": round(loss_val, 4),
                    "utility_loss": round(pg_val, 4),
                    "reg_loss": round(aux_val, 4),
                    "sparsity": round(avg_sparsity, 4),
                    "avg_tokens": round(float(np.mean([ep.stats.total_tokens for ep in episodes])), 1),
                }
            )

    method.eval_mode()
    return history


async def evaluate_method(
    method: BaseMultiAgentMethod,
    eval_samples: List[BenchmarkSample],
    config: ExperimentConfig,
    *,
    concurrency: int = 8,
    save_records_path: Optional[Path] = None,
    training_history: Optional[List[Dict[str, float]]] = None,
) -> Tuple[EvaluationSummary, List[EpisodeResult]]:
    method.eval_mode()
    sandbox = PythonSandbox(timeout_s=5.0)
    sem = asyncio.Semaphore(concurrency)

    async def _eval_one(s: BenchmarkSample) -> EpisodeResult:
        async with sem:
            ep = await method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point, training=False)
            ok, pred = evaluate_prediction(
                s.dataset,
                ep.final_answer,
                s.answer,
                test_code=s.test_code,
                entry_point=s.entry_point,
                prompt=s.question,
                sandbox=sandbox,
            )
            ep.is_correct = ok
            ep.extracted_prediction = pred
            ep.gold_answer = s.answer
            return ep

    episodes = await asyncio.gather(*[_eval_one(s) for s in eval_samples])

    if save_records_path is not None:
        save_records_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_records_path, "w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep.to_record(), ensure_ascii=False) + "\n")

    n = max(1, len(episodes))
    num_correct = sum(1 for ep in episodes if ep.is_correct)
    tot_p = sum(ep.stats.prompt_tokens for ep in episodes)
    tot_c = sum(ep.stats.completion_tokens for ep in episodes)
    tot_all = sum(ep.stats.total_tokens for ep in episodes)
    avg_wc = float(np.mean([ep.wall_clock_s for ep in episodes])) if episodes else 0.0
    avg_oh = float(np.mean([ep.topology_overhead_s for ep in episodes])) if episodes else 0.0
    avg_sp = float(
        np.mean([ep.topology_summary.get("sparsity_ratio", 0.0) for ep in episodes])
    ) if episodes else 0.0
    avg_hsize = float(
        np.mean(
            [
                ep.topology_summary.get("final_avg_hyperedge_size")
                or ep.topology_summary.get("avg_hyperedge_size", 0.0)
                for ep in episodes
            ]
        )
    ) if episodes else 0.0


    evo_ops: Dict[str, List[float]] = {}
    if episodes and episodes[0].evolution_ops:
        for op_name in ("update", "spawn", "merge"):
            per_round = [ep.evolution_ops.get(op_name, []) for ep in episodes if ep.evolution_ops.get(op_name)]
            if per_round:
                max_r = max(len(x) for x in per_round)
                evo_ops[op_name] = [
                    round(float(np.mean([x[r] for x in per_round if r < len(x)])), 3)
                    for r in range(max_r)
                ]

    summary = EvaluationSummary(
        method=method.name,
        dataset=config.dataset,
        ablation=config.topology.ablation,
        adversarial_agents=config.adversarial_agents,
        num_samples=len(episodes),
        num_correct=num_correct,
        accuracy=num_correct / n,
        avg_prompt_tokens=tot_p / n,
        avg_completion_tokens=tot_c / n,
        avg_total_tokens=tot_all / n,
        total_prompt_tokens=tot_p,
        total_completion_tokens=tot_c,
        total_tokens=tot_all,
        avg_wall_clock_s=avg_wc,
        avg_overhead_s=avg_oh,
        avg_sparsity=avg_sp,
        avg_hyperedge_size=avg_hsize,
        evolution_ops_by_round=evo_ops,
        training_history=training_history or [],
    )
    return summary, episodes


async def train_and_evaluate(
    config: ExperimentConfig,
    *,
    llm: Optional[AsyncLLMClient] = None,
    encoder: Optional[NodeEncoder] = None,
    save_outputs: bool = True,
    eval_concurrency: int = 8,
) -> Tuple[EvaluationSummary, List[EpisodeResult]]:
    set_global_seed(config.seed)
    own_llm = llm is None
    llm_client = llm or AsyncLLMClient(config.llm)
    node_enc = encoder or NodeEncoder(
        model_path=config.node_encoder_path,
        device=config.device,
        use_modelscope=config.use_modelscope,
    )

    try:
        train_split, eval_split = load_benchmark(
            config.dataset,
            data_dir=config.data_dir,
            train_size=config.train_size,
            eval_size=config.eval_size,
            seed=config.seed,
        )
        method = build_method(config.method, config, llm_client, node_enc)
        history = await train_policy(method, train_split, config)

        tag_parts = [config.dataset, config.method]
        if config.topology.ablation:
            tag_parts.append(config.topology.ablation)
        if config.adversarial_agents > 0:
            tag_parts.append(f"adv{config.adversarial_agents}")
        run_tag = "_".join(tag_parts)

        if save_outputs and method.trainable_module() is not None and history:
            ckpt_dir = Path(config.checkpoint_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            method.save_checkpoint(str(ckpt_dir / f"{run_tag}.pt"))

        out_dir = Path(config.output_dir)
        records_path = (out_dir / "records" / f"{run_tag}.jsonl") if save_outputs else None
        summary, episodes = await evaluate_method(
            method,
            eval_split,
            config,
            concurrency=eval_concurrency,
            save_records_path=records_path,
            training_history=history,
        )

        if save_outputs:
            summary_dir = out_dir / "summaries"
            summary_dir.mkdir(parents=True, exist_ok=True)
            with open(summary_dir / f"{run_tag}.json", "w", encoding="utf-8") as f:
                json.dump(summary.to_dict(), f, indent=2, ensure_ascii=False)

        return summary, episodes
    finally:
        if own_llm:
            await llm_client.aclose()
