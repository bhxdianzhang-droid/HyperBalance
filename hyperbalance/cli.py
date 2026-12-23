from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn

from hyperbalance.config import ExperimentConfig, load_env_files
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient
from hyperbalance.evaluation.runner import train_and_evaluate
from hyperbalance.methods import AVAILABLE_METHODS, build_method


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hyperbalance", description="HyperBalance: Hypergraph-based Topology Optimization for Reliable Multi-Agent Communication (ACM MM 2026)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Train and evaluate on a benchmark dataset.")
    p_run.add_argument("--config", type=str, default=None)
    p_run.add_argument("--method", type=str, default="hyperbalance", choices=AVAILABLE_METHODS)
    p_run.add_argument("--dataset", type=str, default="gsm8k")
    p_run.add_argument("--data-dir", type=str, default="datasets")
    p_run.add_argument("--output-dir", type=str, default="results")
    p_run.add_argument("--train-size", type=int, default=40)
    p_run.add_argument("--eval-size", type=int, default=100)
    p_run.add_argument("--num-agents", type=int, default=5)
    p_run.add_argument("--num-rounds", type=int, default=3)
    p_run.add_argument("--top-k", type=int, default=2)
    p_run.add_argument("--zeta", type=float, default=0.1)
    p_run.add_argument("--ablation", type=str, default=None)
    p_run.add_argument("--adversarial-agents", type=int, default=0)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--concurrency", type=int, default=8)
    p_run.add_argument("--thinking", type=str, default="disabled", choices=["disabled", "enabled", "auto"])

    p_solve = sub.add_parser("solve", help="Solve a single query interactively.")
    p_solve.add_argument("--question", type=str, required=True)
    p_solve.add_argument("--method", type=str, default="hyperbalance", choices=AVAILABLE_METHODS)
    p_solve.add_argument("--dataset", type=str, default="gsm8k")
    p_solve.add_argument("--num-rounds", type=int, default=3)

    p_hpe = sub.add_parser("hpe", help="Run causal Hyperedge Propagation Effect (HPE / THPE) analysis.")
    p_hpe.add_argument("--dataset", type=str, default="aqua")
    p_hpe.add_argument("--data-dir", type=str, default="datasets")
    p_hpe.add_argument("--num-samples", type=int, default=20)
    p_hpe.add_argument("--output", type=str, default="results/hpe_causal_analysis.json")

    p_srv = sub.add_parser("serve", help="Start FastAPI deployment server.")
    p_srv.add_argument("--host", type=str, default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)

    return parser


def main() -> None:
    load_env_files()
    args = build_parser().parse_args()

    if args.command == "run":
        cfg = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
        cfg.method = args.method
        cfg.dataset = args.dataset
        cfg.data_dir = args.data_dir
        cfg.output_dir = args.output_dir
        cfg.train_size = args.train_size
        cfg.eval_size = args.eval_size
        cfg.topology.num_agents = args.num_agents
        cfg.topology.num_rounds = args.num_rounds
        cfg.topology.top_k = args.top_k
        cfg.topology.sparsity_zeta = args.zeta
        cfg.topology.ablation = args.ablation
        cfg.adversarial_agents = args.adversarial_agents
        cfg.seed = args.seed
        cfg.llm.thinking_mode = args.thinking
        summary, _ = asyncio.run(train_and_evaluate(cfg, eval_concurrency=args.concurrency))
        print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))

    elif args.command == "solve":
        cfg = ExperimentConfig(method=args.method, dataset=args.dataset)
        cfg.topology.num_rounds = args.num_rounds
        async def _go() -> None:
            llm = AsyncLLMClient(cfg.llm)
            enc = NodeEncoder(model_path=cfg.node_encoder_path, device=cfg.device, use_modelscope=cfg.use_modelscope)
            try:
                m = build_method(cfg.method, cfg, llm, enc)
                m.eval_mode()
                ep = await m.solve(args.question, sample_id="cli_query")
                print(json.dumps(ep.to_record(), indent=2, ensure_ascii=False))
            finally:
                await llm.aclose()
        asyncio.run(_go())

    elif args.command == "hpe":
        from hyperbalance.data.loader import load_benchmark
        from hyperbalance.evaluation.hpe import run_hpe_causal_analysis
        cfg = ExperimentConfig(dataset=args.dataset, data_dir=args.data_dir)
        async def _hpe() -> None:
            llm = AsyncLLMClient(cfg.llm)
            enc = NodeEncoder(model_path=cfg.node_encoder_path, device=cfg.device, use_modelscope=cfg.use_modelscope)
            try:
                _, eval_split = load_benchmark(cfg.dataset, data_dir=cfg.data_dir, train_size=0, eval_size=args.num_samples)
                res = await run_hpe_causal_analysis(cfg, eval_split, llm, enc)
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(res, f, indent=2, ensure_ascii=False)
                print(json.dumps(res, indent=2, ensure_ascii=False))
            finally:
                await llm.aclose()
        asyncio.run(_hpe())

    elif args.command == "serve":
        from hyperbalance.server.app import create_app
        uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
