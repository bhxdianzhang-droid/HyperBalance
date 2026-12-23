from __future__ import annotations

from typing import List

from hyperbalance.config import ExperimentConfig
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient
from hyperbalance.methods.base import BaseMultiAgentMethod, EpisodeResult
from hyperbalance.baselines import (
    AgentDropoutMethod,
    AgentPruneMethod,
    GDesignerMethod,
    SingleAgentMethod,
    StaticTopologyMethod,
)
from hyperbalance.methods.hyperbalance import HyperBalanceMethod

AVAILABLE_METHODS: List[str] = [
    "hyperbalance",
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
]


def build_method(
    method_name: str,
    config: ExperimentConfig,
    llm: AsyncLLMClient,
    encoder: NodeEncoder,
) -> BaseMultiAgentMethod:
    key = method_name.lower().strip().replace("-", "_")
    if key == "hyperbalance":
        return HyperBalanceMethod(config, llm, encoder)
    if key in {"vanilla", "cot", "sc_cot"}:
        return SingleAgentMethod(config, llm, encoder, variant=key)
    if key in {"chain", "star", "tree", "complete", "random", "llm_debate"}:
        return StaticTopologyMethod(config, llm, encoder, mode=key)
    if key == "g_designer":
        return GDesignerMethod(config, llm, encoder)
    if key == "agentprune":
        return AgentPruneMethod(config, llm, encoder)
    if key == "agentdropout":
        return AgentDropoutMethod(config, llm, encoder)
    raise ValueError(f"Unknown method '{method_name}'. Available: {AVAILABLE_METHODS}")


__all__ = [
    "AVAILABLE_METHODS",
    "BaseMultiAgentMethod",
    "EpisodeResult",
    "HyperBalanceMethod",
    "SingleAgentMethod",
    "StaticTopologyMethod",
    "GDesignerMethod",
    "AgentPruneMethod",
    "AgentDropoutMethod",
    "build_method",
]
