from __future__ import annotations

import asyncio
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperbalance.config import ExperimentConfig
from hyperbalance.core.agents import domain_category
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.hypergraph import PairwiseGCNConv
from hyperbalance.core.llm import AsyncLLMClient, TokenStats
from hyperbalance.data.evaluators import extract_math_answer, extract_mcqa_answer
from hyperbalance.methods.base import BaseMultiAgentMethod, EpisodeResult


def _single_agent_prompts(dataset: str, question: str, cot: bool) -> List[Dict[str, str]]:
    cat = domain_category(dataset)
    if cat == "code":
        sys_p = (
            "You are an expert Python developer. Output only a complete, correct Python implementation "
            "inside a single ```python``` code block."
        )
        usr_p = (
            f"Think carefully through edge cases, then implement:\n\n{question}"
            if cot
            else f"Implement the following Python function:\n\n{question}"
        )
    elif cat in {"qa", "math_mcqa"}:
        letters = "A, B, C, D, or E" if dataset.lower() == "aqua" else "A, B, C, or D"
        sys_p = f"Answer multiple-choice questions accurately. End with `Final Answer: <LETTER>` ({letters})."
        usr_p = (
            f"Let's think step by step to answer this question:\n\n{question}\n\nEnd with `Final Answer: <LETTER>`."
            if cot
            else f"{question}\n\nProvide your choice directly as `Final Answer: <LETTER>`."
        )
    else:
        sys_p = "Solve math problems accurately. End your response with `Final Answer: <NUMBER>` (no units)."
        usr_p = (
            f"Let's think step by step:\n\n{question}\n\nEnd with `Final Answer: <NUMBER>`."
            if cot
            else f"{question}\n\nGive the final numeric answer as `Final Answer: <NUMBER>`."
        )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]


class SingleAgentMethod(BaseMultiAgentMethod):

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder, variant: str = "vanilla") -> None:
        super().__init__(config, llm, encoder)
        self.variant = variant
        self.name = variant

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t0 = time.perf_counter()
        ep_stats = TokenStats()

        if self.variant == "vanilla":
            msgs = _single_agent_prompts(self.dataset, question, cot=False)
            resp = await self.llm.complete(msgs, temperature=self.config.llm.single_agent_temperature)
            ep_stats.add(resp.stats)
            final = resp.content
        elif self.variant == "cot":
            msgs = _single_agent_prompts(self.dataset, question, cot=True)
            resp = await self.llm.complete(msgs, temperature=self.config.llm.single_agent_temperature)
            ep_stats.add(resp.stats)
            final = resp.content
        else:
            msgs = _single_agent_prompts(self.dataset, question, cot=True)
            resps = await asyncio.gather(*[self.llm.complete(msgs, temperature=0.8) for _ in range(5)])
            for r in resps:
                ep_stats.add(r.stats)
            cat = domain_category(self.dataset)
            if cat == "code":
                final = resps[0].content
                for r in resps:
                    sb = self.agents[0].sandbox.run_internal_doctests(r.content, question, entry_point=entry_point)
                    if sb.passed:
                        final = r.content
                        break
            else:
                extracted = [
                    extract_mcqa_answer(r.content, "ABCDE" if self.dataset.lower() == "aqua" else "ABCD")
                    if cat in {"qa", "math_mcqa"}
                    else extract_math_answer(r.content)
                    for r in resps
                ]
                valid = [e for e in extracted if e]
                if valid:
                    winner = Counter(valid).most_common(1)[0][0]
                    final = next(r.content for r, e in zip(resps, extracted) if e == winner)
                else:
                    final = resps[0].content

        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final,
            stats=ep_stats,
            wall_clock_s=time.perf_counter() - t0,
            topology_summary={"type": self.variant, "num_agents": 1},
        )


def _static_adjacency(mode: str, n: int, seed: int = 42) -> List[List[int]]:
    adj = [[0] * n for _ in range(n)]
    if mode == "chain":
        for i in range(n - 1):
            adj[i][i + 1] = 1
    elif mode == "star":
        for i in range(1, n):
            adj[0][i] = 1
            adj[i][0] = 1
    elif mode == "tree":
        for i in range(n):
            left, right = 2 * i + 1, 2 * i + 2
            if left < n:
                adj[i][left] = 1
            if right < n:
                adj[i][right] = 1
    elif mode in {"complete", "llm_debate"}:
        for i in range(n):
            for j in range(n):
                if i != j:
                    adj[i][j] = 1
    elif mode == "random":
        rng = random.Random(seed)
        for i in range(n):
            for j in range(n):
                if i != j and rng.random() < 0.5:
                    adj[i][j] = 1
    return adj


class PairwiseGraphRunnerMixin:

    async def _run_pairwise_rounds(
        self: BaseMultiAgentMethod,
        question: str,
        adj_per_round: List[List[List[int]]],
        active_nodes_per_round: Optional[List[List[int]]] = None,
        entry_point: str = "",
        interventions: Optional[Dict[int, str]] = None,
    ) -> Tuple[str, TokenStats, List[Dict[str, object]], Dict[str, float]]:
        ep_stats = TokenStats()
        interventions = interventions or {}
        n = len(self.agents)
        num_rounds = len(adj_per_round)
        prev_outputs: Dict[int, str] = {}
        round_traces: List[Dict[str, object]] = []
        raw_prompt_chars = 0
        unique_output_chars = 0

        for r in range(num_rounds):
            adj = adj_per_round[r]
            active = active_nodes_per_round[r] if active_nodes_per_round else list(range(n))
            tasks = []
            for idx in active:
                if r == 0:
                    ctx = ""
                else:

                    preds = [u for u in range(n) if adj[u][idx] > 0 and u in prev_outputs]
                    ctx = "\n\n".join(
                        f"Message from {self.profiles[u].role} (agent_{u}):\n{prev_outputs[u]}" for u in preds
                    )
                raw_prompt_chars += len(ctx)
                tasks.append(
                    self.agents[idx].act(
                        question,
                        peer_context=ctx,
                        entry_point=entry_point,
                        forced_output=interventions.get(idx),
                    )
                )

            results = await asyncio.gather(*tasks)
            cur_outputs: Dict[int, str] = dict(prev_outputs)
            round_rec: Dict[str, object] = {"round": r + 1, "active_agents": active, "agents": {}}
            for idx, (out, resp) in zip(active, results):
                cur_outputs[idx] = out
                unique_output_chars += len(out)
                ep_stats.add(resp.stats)
                round_rec["agents"][self.profiles[idx].role] = out
            prev_outputs = cur_outputs
            round_traces.append(round_rec)


        final_dict = {self.profiles[i].role: prev_outputs[i] for i in range(n) if i in prev_outputs}
        agg_resp = await self.summarizer.aggregate(question, agent_outputs=final_dict)
        ep_stats.add(agg_resp.stats)
        rep_ratio = raw_prompt_chars / max(1, unique_output_chars)
        return agg_resp.content, ep_stats, round_traces, {"prompt_to_unique_memory_ratio": round(rep_ratio, 3)}


class StaticTopologyMethod(PairwiseGraphRunnerMixin, BaseMultiAgentMethod):

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder, mode: str = "complete") -> None:
        super().__init__(config, llm, encoder)
        self.mode = mode
        self.name = mode

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t0 = time.perf_counter()
        n = len(self.agents)
        adj = _static_adjacency(self.mode, n, seed=self.config.seed + hash(sample_id) % 997)
        adj_rounds = [adj for _ in range(self.config.topology.num_rounds)]
        final, stats, traces, rep = await self._run_pairwise_rounds(
            question, adj_rounds, entry_point=entry_point, interventions=interventions
        )
        num_edges = sum(sum(row) for row in adj)
        sparsity = 1.0 - num_edges / max(1, n * (n - 1))
        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final,
            stats=stats,
            wall_clock_s=time.perf_counter() - t0,
            topology_summary={"type": self.mode, "num_edges": num_edges, "sparsity_ratio": round(sparsity, 4)},
            round_traces=traces,
            replication_stats=rep,
        )


class GDesignerNet(nn.Module):

    def __init__(self, in_dim: int = 384, hidden_dim: int = 64) -> None:
        super().__init__()
        self.gcn1 = PairwiseGCNConv(in_dim * 2, hidden_dim)
        self.gcn2 = PairwiseGCNConv(hidden_dim, hidden_dim)
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, X_agent: torch.Tensor, x_task: torch.Tensor, role_adj: torch.Tensor) -> torch.Tensor:
        N = X_agent.shape[0]
        feat = torch.cat([X_agent, x_task.unsqueeze(0).expand(N, -1)], dim=-1)
        h = F.relu(self.gcn1(feat, role_adj))
        h = self.gcn2(h, role_adj)
        z = self.mlp(h)
        logits = (z @ z.t()) / (z.shape[-1] ** 0.5)
        probs = torch.sigmoid(logits)
        return probs


class GDesignerMethod(PairwiseGraphRunnerMixin, BaseMultiAgentMethod):

    name = "g_designer"

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder) -> None:
        super().__init__(config, llm, encoder)
        self.net = GDesignerNet(in_dim=encoder.dim, hidden_dim=config.topology.hidden_dim).to(self.device)

    def trainable_module(self) -> Optional[nn.Module]:
        return self.net

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t0 = time.perf_counter()
        t_topo0 = time.perf_counter()
        n = len(self.agents)
        X_agent = self.get_agent_embeddings()
        x_task = self.encoder.encode_one(question).to(self.device)
        role_adj = torch.ones((n, n), device=self.device) - torch.eye(n, device=self.device)

        ctx_grad = torch.enable_grad() if training else torch.no_grad()
        with ctx_grad:
            probs = self.net(X_agent, x_task, role_adj).clamp(1e-5, 1.0 - 1e-5)
            adj = [[0] * n for _ in range(n)]
            lp_terms: List[torch.Tensor] = []
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    p = probs[i, j]
                    take = (torch.rand(1, device=self.device).item() < float(p.item())) if training else (float(p.item()) >= 0.5)
                    if take:
                        adj[i][j] = 1
                        lp_terms.append(torch.log(p))
                    else:
                        lp_terms.append(torch.log(1.0 - p))

            if sum(sum(r) for r in adj) == 0:
                for i in range(n - 1):
                    adj[i][i + 1] = 1
            log_prob = torch.stack(lp_terms).sum() if lp_terms else torch.tensor(0.0, device=self.device)
            aux_loss = 0.05 * probs.mean()

        topo_overhead = time.perf_counter() - t_topo0
        adj_rounds = [adj for _ in range(self.config.topology.num_rounds)]
        final, stats, traces, rep = await self._run_pairwise_rounds(
            question, adj_rounds, entry_point=entry_point, interventions=interventions
        )
        num_edges = sum(sum(r) for r in adj)
        sparsity = 1.0 - num_edges / max(1, n * (n - 1))
        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final,
            stats=stats,
            wall_clock_s=time.perf_counter() - t0,
            topology_overhead_s=topo_overhead,
            topology_summary={"type": "g_designer", "num_edges": num_edges, "sparsity_ratio": round(sparsity, 4)},
            round_traces=traces,
            replication_stats=rep,
            log_prob=log_prob if training else None,
            aux_loss=aux_loss if training else None,
        )


class AgentPruneNet(nn.Module):

    def __init__(self, num_agents: int) -> None:
        super().__init__()
        self.edge_logits = nn.Parameter(torch.zeros(num_agents, num_agents))

    def forward(self) -> torch.Tensor:
        return torch.sigmoid(self.edge_logits)


class AgentPruneMethod(PairwiseGraphRunnerMixin, BaseMultiAgentMethod):

    name = "agentprune"

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder) -> None:
        super().__init__(config, llm, encoder)
        self.net = AgentPruneNet(len(self.agents)).to(self.device)
        self.prune_ratio = 0.4

    def trainable_module(self) -> Optional[nn.Module]:
        return self.net

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t0 = time.perf_counter()
        t_topo0 = time.perf_counter()
        n = len(self.agents)
        ctx_grad = torch.enable_grad() if training else torch.no_grad()
        with ctx_grad:
            probs = self.net().clamp(1e-5, 1.0 - 1e-5)
            off_diag = [
                (i, j, float(probs[i, j].item())) for i in range(n) for j in range(n) if i != j
            ]
            off_diag.sort(key=lambda x: x[2], reverse=True)
            keep_n = max(n - 1, int(len(off_diag) * (1.0 - self.prune_ratio)))
            keep_set = {(i, j) for i, j, _ in off_diag[:keep_n]}

            adj = [[0] * n for _ in range(n)]
            lp_terms: List[torch.Tensor] = []
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    p = probs[i, j]
                    take = (
                        (torch.rand(1, device=self.device).item() < float(p.item()))
                        if training
                        else ((i, j) in keep_set)
                    )
                    if take:
                        adj[i][j] = 1
                        lp_terms.append(torch.log(p))
                    else:
                        lp_terms.append(torch.log(1.0 - p))
            log_prob = torch.stack(lp_terms).sum()
            aux_loss = 0.08 * probs.mean()

        topo_overhead = time.perf_counter() - t_topo0
        adj_rounds = [adj for _ in range(self.config.topology.num_rounds)]
        final, stats, traces, rep = await self._run_pairwise_rounds(
            question, adj_rounds, entry_point=entry_point, interventions=interventions
        )
        num_edges = sum(sum(r) for r in adj)
        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final,
            stats=stats,
            wall_clock_s=time.perf_counter() - t0,
            topology_overhead_s=topo_overhead,
            topology_summary={
                "type": "agentprune",
                "num_edges": num_edges,
                "sparsity_ratio": round(1.0 - num_edges / max(1, n * (n - 1)), 4),
            },
            round_traces=traces,
            replication_stats=rep,
            log_prob=log_prob if training else None,
            aux_loss=aux_loss if training else None,
        )


class AgentDropoutNet(nn.Module):

    def __init__(self, num_agents: int, num_rounds: int) -> None:
        super().__init__()
        self.node_logits = nn.Parameter(torch.ones(num_rounds, num_agents) * 0.5)
        self.edge_logits = nn.Parameter(torch.zeros(num_rounds, num_agents, num_agents))

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.sigmoid(self.node_logits), torch.sigmoid(self.edge_logits)


class AgentDropoutMethod(PairwiseGraphRunnerMixin, BaseMultiAgentMethod):

    name = "agentdropout"

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder) -> None:
        super().__init__(config, llm, encoder)
        self.net = AgentDropoutNet(len(self.agents), config.topology.num_rounds).to(self.device)

    def trainable_module(self) -> Optional[nn.Module]:
        return self.net

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t0 = time.perf_counter()
        t_topo0 = time.perf_counter()
        n = len(self.agents)
        K = self.config.topology.num_rounds
        ctx_grad = torch.enable_grad() if training else torch.no_grad()
        with ctx_grad:
            node_p, edge_p = self.net()
            node_p = node_p.clamp(1e-5, 1.0 - 1e-5)
            edge_p = edge_p.clamp(1e-5, 1.0 - 1e-5)

            adj_rounds: List[List[List[int]]] = []
            active_rounds: List[List[int]] = []
            lp_terms: List[torch.Tensor] = []

            for r in range(K):

                scores = [(i, float(node_p[r, i].item())) for i in range(n)]
                scores.sort(key=lambda x: x[1], reverse=True)
                keep_k = n if r == 0 else max(3, n - 1)
                active = sorted([i for i, _ in scores[:keep_k]])
                for i in range(n):
                    p = node_p[r, i]
                    lp_terms.append(torch.log(p) if i in active else torch.log(1.0 - p))
                active_rounds.append(active)

                adj = [[0] * n for _ in range(n)]
                for i in active:
                    for j in active:
                        if i == j:
                            continue
                        p = edge_p[r, i, j]
                        take = (
                            (torch.rand(1, device=self.device).item() < float(p.item()))
                            if training
                            else (float(p.item()) >= 0.45)
                        )
                        if take:
                            adj[i][j] = 1
                            lp_terms.append(torch.log(p))
                        else:
                            lp_terms.append(torch.log(1.0 - p))
                adj_rounds.append(adj)

            log_prob = torch.stack(lp_terms).sum()
            aux_loss = 0.06 * (node_p.mean() + edge_p.mean())

        topo_overhead = time.perf_counter() - t_topo0
        final, stats, traces, rep = await self._run_pairwise_rounds(
            question, adj_rounds, active_nodes_per_round=active_rounds, entry_point=entry_point, interventions=interventions
        )
        avg_edges = sum(sum(sum(row) for row in adj) for adj in adj_rounds) / max(1, K)
        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final,
            stats=stats,
            wall_clock_s=time.perf_counter() - t0,
            topology_overhead_s=topo_overhead,
            topology_summary={
                "type": "agentdropout",
                "avg_edges": round(avg_edges, 2),
                "active_per_round": [len(a) for a in active_rounds],
                "sparsity_ratio": round(1.0 - avg_edges / max(1, n * (n - 1)), 4),
            },
            round_traces=traces,
            replication_stats=rep,
            log_prob=log_prob if training else None,
            aux_loss=aux_loss if training else None,
        )
