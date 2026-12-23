from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path
from typing import Optional

from hyperbalance.config import ExperimentConfig, load_env_files
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient
from hyperbalance.data.loader import load_benchmark
from hyperbalance.evaluation.hpe import run_hpe_causal_analysis
from hyperbalance.evaluation.runner import train_and_evaluate

DEFAULT_BENCHMARKS = ["mmlu", "gsm8k", "scienceqa", "svamp", "aqua", "humaneval", "math"]
DEFAULT_METHODS = [
    "vanilla",
    "cot",
    "sc_cot",
    "chain",
    "star",
    "tree",
    "complete",
    "random",
    "llm_debate",
    "g_designer",
    "agentprune",
    "agentdropout",
    "hyperbalance",
]
ABLATIONS = ["wo_dense_view", "wo_sparse_view", "wo_gating", "wo_vae", "wo_nuclear", "wo_distillation"]


def _run_tag(dataset: str, method: str, ablation: Optional[str] = None, adv: int = 0) -> str:
    parts = [dataset, method]
    if ablation:
        parts.append(ablation)
    if adv > 0:
        parts.append(f"adv{adv}")
    return "_".join(parts)


async def run_one(
    base_cfg: ExperimentConfig,
    llm: AsyncLLMClient,
    encoder: NodeEncoder,
    *,
    dataset: str,
    method: str,
    ablation: Optional[str] = None,
    adv: int = 0,
    top_k: int = 2,
    zeta: float = 0.1,
    concurrency: int = 8,
    skip_existing: bool = True,
    reuse_dir: Optional[Path] = None,
    tag_suffix: str = "",
) -> dict:
    tag = _run_tag(dataset, method, ablation, adv) + tag_suffix
    out_summary = Path(base_cfg.output_dir) / "summaries" / f"{tag}.json"
    out_records = Path(base_cfg.output_dir) / "records" / f"{tag}.jsonl"

    if skip_existing and out_summary.is_file():
        print(f"[SKIP] {tag}")
        return json.loads(out_summary.read_text(encoding="utf-8"))

    if reuse_dir and not tag_suffix:
        src_s = reuse_dir / "summaries" / f"{tag}.json"
        src_r = reuse_dir / "records" / f"{tag}.jsonl"
        if src_s.is_file():
            out_summary.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_s, out_summary)
            if src_r.is_file():
                out_records.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_r, out_records)
            print(f"[REUSE] {tag} <- {reuse_dir}")
            return json.loads(out_summary.read_text(encoding="utf-8"))

    cfg = base_cfg.model_copy(deep=True)
    cfg.dataset = dataset
    cfg.method = method
    cfg.topology.ablation = ablation
    cfg.adversarial_agents = adv
    cfg.topology.top_k = top_k
    cfg.topology.sparsity_zeta = zeta
    if method not in {"hyperbalance", "g_designer", "agentprune", "agentdropout"}:
        cfg.train_size = 0

    print(f"[RUN] {tag} (train={cfg.train_size}, eval={cfg.eval_size}, k={top_k}, zeta={zeta})")
    summary, _ = await train_and_evaluate(cfg, llm=llm, encoder=encoder, save_outputs=True, eval_concurrency=concurrency)
    res = summary.to_dict()
    if tag_suffix:
        default_tag = _run_tag(dataset, method, ablation, adv)
        src_s = Path(base_cfg.output_dir) / "summaries" / f"{default_tag}.json"
        if src_s.is_file():
            shutil.copy2(src_s, out_summary)
    print(f"  -> acc={res['accuracy_pct']:.2f}% | tokens={res['avg_total_tokens']:.0f} (prompt={res['avg_prompt_tokens']:.0f}) | time={res['avg_wall_clock_s']:.2f}s")
    return res


async def main_async(args: argparse.Namespace) -> None:
    load_env_files()
    cfg = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
    cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    cfg.train_size = args.train_size
    cfg.eval_size = args.eval_size
    cfg.train_epochs = args.train_epochs
    cfg.seed = args.seed
    cfg.llm.thinking_mode = args.thinking
    cfg.llm.max_concurrency = max(cfg.llm.max_concurrency, args.concurrency * 4)

    llm = AsyncLLMClient(cfg.llm)
    encoder = NodeEncoder(model_path=cfg.node_encoder_path, device=cfg.device, use_modelscope=cfg.use_modelscope)
    reuse_dir = Path(args.reuse_baselines_dir) if args.reuse_baselines_dir else None

    try:

        for ds in args.benchmarks:
            for m in args.methods:
                await run_one(
                    cfg, llm, encoder,
                    dataset=ds, method=m,
                    concurrency=args.concurrency,
                    skip_existing=args.skip_existing,
                    reuse_dir=reuse_dir if m != "hyperbalance" else None,
                )


        if args.run_ablations:
            for ds in args.ablation_datasets:
                for abl in ABLATIONS:
                    await run_one(
                        cfg, llm, encoder,
                        dataset=ds, method="hyperbalance", ablation=abl,
                        concurrency=args.concurrency,
                        skip_existing=args.skip_existing,
                    )


        if args.run_hpe:
            hpe_out = Path(cfg.output_dir) / "hpe_causal_analysis.json"
            if not (args.skip_existing and hpe_out.is_file()):
                hpe_cfg = cfg.model_copy(deep=True)
                hpe_cfg.dataset = args.hpe_dataset
                _, eval_split = load_benchmark(
                    args.hpe_dataset, data_dir=cfg.data_dir, train_size=0, eval_size=args.hpe_samples, seed=cfg.seed
                )
                print(f"[RUN] HPE Causal Analysis on {args.hpe_dataset} ({len(eval_split)} samples)")
                hpe_res = await run_hpe_causal_analysis(hpe_cfg, eval_split, llm, encoder)
                hpe_out.parent.mkdir(parents=True, exist_ok=True)
                hpe_out.write_text(json.dumps(hpe_res, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"[OK] Saved HPE causal results -> {hpe_out}")


        if args.run_adversarial:
            ds_adv = args.adversarial_dataset
            for m in ["complete", "g_designer", "agentprune", "hyperbalance"]:
                await run_one(
                    cfg, llm, encoder,
                    dataset=ds_adv, method=m, adv=1,
                    concurrency=args.concurrency, skip_existing=args.skip_existing,
                    reuse_dir=reuse_dir if m != "hyperbalance" else None,
                )
    finally:
        await llm.aclose()


def main() -> None:
    p = argparse.ArgumentParser(description="Run HyperBalance (ACM MM 2026) experiments.")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--data-dir", type=str, default="datasets")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--train-size", type=int, default=24)
    p.add_argument("--eval-size", type=int, default=50)
    p.add_argument("--train-epochs", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thinking", type=str, default="disabled")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--reuse-baselines-dir", type=str, default=None)
    p.add_argument("--run-ablations", action="store_true")
    p.add_argument("--ablation-datasets", nargs="+", default=["mmlu", "aqua", "humaneval"])
    p.add_argument("--run-hpe", action="store_true")
    p.add_argument("--hpe-dataset", type=str, default="aqua")
    p.add_argument("--hpe-samples", type=int, default=16)
    p.add_argument("--run-adversarial", action="store_true")
    p.add_argument("--adversarial-dataset", type=str, default="aqua")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
