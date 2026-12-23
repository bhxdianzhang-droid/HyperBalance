from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hyperbalance import __version__
from hyperbalance.config import ExperimentConfig, load_env_files
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient
from hyperbalance.methods import AVAILABLE_METHODS, build_method


class SolveRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Task prompt or problem statement.")
    method: str = Field(default="hyperbalance", description="One of hyperbalance or supported multi-agent baselines (see GET /methods).")
    dataset: str = Field(default="gsm8k", description="Domain profile: gsm8k, humaneval, mmlu, aqua, math, etc.")
    num_agents: int = Field(default=5, ge=1, le=12)
    num_rounds: int = Field(default=3, ge=1, le=5)
    top_k: int = Field(default=2, ge=1, le=6)
    sparsity_zeta: float = Field(default=0.1, ge=0.0, le=2.0)


class SolveResponse(BaseModel):
    method: str
    dataset: str
    final_answer: str
    tokens: Dict[str, Any]
    wall_clock_s: float
    topology_summary: Dict[str, Any]
    evolution_ops: Dict[str, List[int]]


def create_app(
    base_config: Optional[ExperimentConfig] = None,
    llm_client: Optional[AsyncLLMClient] = None,
    encoder: Optional[NodeEncoder] = None,
) -> FastAPI:
    load_env_files()
    cfg_default = base_config or ExperimentConfig()
    app = FastAPI(
        title="HyperBalance API",
        description="HyperBalance: Hypergraph-based Topology Optimization for Reliable Multi-Agent Communication (ACM MM 2026)",
        version=__version__,
    )

    state: Dict[str, Any] = {"llm": llm_client, "encoder": encoder}

    def _get_components() -> tuple[AsyncLLMClient, NodeEncoder]:
        if state["llm"] is None:
            state["llm"] = AsyncLLMClient(cfg_default.llm)
        if state["encoder"] is None:
            state["encoder"] = NodeEncoder(
                model_path=cfg_default.node_encoder_path,
                device=cfg_default.device,
                use_modelscope=cfg_default.use_modelscope,
            )
        return state["llm"], state["encoder"]

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {"status": "ok", "version": __version__, "default_model": cfg_default.llm.model}

    @app.get("/methods")
    async def list_methods() -> Dict[str, List[str]]:
        return {"methods": AVAILABLE_METHODS}

    @app.post("/solve", response_model=SolveResponse)
    async def solve(req: SolveRequest) -> SolveResponse:
        if req.method.lower().replace("-", "_") not in AVAILABLE_METHODS:
            raise HTTPException(status_code=400, detail=f"Unsupported method '{req.method}'. Choose from {AVAILABLE_METHODS}")
        llm, enc = _get_components()
        run_cfg = cfg_default.model_copy(deep=True)
        run_cfg.method = req.method
        run_cfg.dataset = req.dataset
        run_cfg.topology.num_agents = req.num_agents
        run_cfg.topology.num_rounds = req.num_rounds
        run_cfg.topology.top_k = req.top_k
        run_cfg.topology.sparsity_zeta = req.sparsity_zeta

        method = build_method(req.method, run_cfg, llm, enc)
        method.eval_mode()
        ep = await method.solve(req.question, sample_id="api_request", training=False)
        return SolveResponse(
            method=ep.method,
            dataset=ep.dataset,
            final_answer=ep.final_answer,
            tokens=ep.stats.to_dict(),
            wall_clock_s=round(ep.wall_clock_s, 4),
            topology_summary=ep.topology_summary,
            evolution_ops=ep.evolution_ops,
        )

    return app
