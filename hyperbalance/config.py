from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


def load_env_files(extra_env: Optional[str | Path] = None) -> None:
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
        Path(__file__).resolve().parent.parent.parent / ".env",
    ]
    if extra_env is not None:
        candidates.insert(0, Path(extra_env))
    for path in candidates:
        if path.is_file():
            load_dotenv(path, override=False)


class LLMConfig(BaseModel):

    model: str = Field(default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-flash"))
    base_url: str = Field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    api_key_env: str = Field(default="DEEPSEEK_API_KEY")
    temperature: float = Field(default=0.5, ge=0.0, le=2.0)
    single_agent_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=32, le=16384)
    timeout_s: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=4, ge=0)
    max_concurrency: int = Field(default_factory=lambda: int(os.getenv("MAX_CONCURRENCY", "20")), ge=1)
    thinking_mode: Literal["disabled", "enabled", "auto"] = Field(default="disabled")
    reasoning_effort: Literal["low", "high", "max"] = Field(default="low")

    def resolve_api_key(self) -> str:
        load_env_files()
        key = os.getenv(self.api_key_env, "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                f"API key not found. Set {self.api_key_env} in your environment or .env file."
            )
        return key


class TopologyConfig(BaseModel):

    num_agents: int = Field(default=5, ge=1, le=32)
    num_rounds: int = Field(default=3, ge=1, le=10)
    embedding_dim: int = Field(default=384, ge=16)
    hidden_dim: int = Field(default=64, ge=8)
    decoder_hidden_dim: int = Field(default=128, ge=8)
    low_rank: int = Field(default=16, ge=1)
    gumbel_tau: float = Field(default=0.1, gt=0.0)
    sparsity_zeta: float = Field(default=0.1, ge=0.0)
    top_k: int = Field(default=2, ge=1)
    kl_weight: float = Field(default=0.1, ge=0.0)
    anchor_weight: float = Field(default=0.1, ge=0.0)

    mem_working_cap: int = Field(default=512, ge=64)
    mem_abstract_cap: int = Field(default=256, ge=32)
    mem_meta_cap: int = Field(default=128, ge=32)
    op_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    token_penalty_lambda1: float = Field(default=0.15, ge=0.0)
    edge_penalty_lambda2: float = Field(default=0.05, ge=0.0)
    token_budget: float = Field(default=8000.0, gt=0.0)

    use_hyper_attention: bool = Field(default=True, description="Query-conditioned hyperedge attention weights.")
    use_group_advantage: bool = Field(default=True, description="Group-relative advantage normalization for REINFORCE.")
    use_compact_distillation: bool = Field(default=True, description="Conditional information bottleneck hyperedge synthesis.")
    use_code_verification: bool = Field(default=True, description="Sandboxed Python execution feedback inside hyperedges.")
    use_confidence_gating: bool = Field(default=True, description="Confidence-calibrated pair-level reliability gating.")

    ablation: Optional[str] = Field(default=None)


class ExperimentConfig(BaseModel):

    method: str = Field(default="hyperbalance")
    dataset: str = Field(default="gsm8k")
    data_dir: str = Field(default="datasets")
    output_dir: str = Field(default="results")
    checkpoint_dir: str = Field(default="checkpoints")
    node_encoder_path: str = Field(
        default_factory=lambda: os.getenv("NODE_ENCODER_PATH", "sentence-transformers/all-MiniLM-L6-v2")
    )
    use_modelscope: bool = Field(default_factory=lambda: os.getenv("USE_MODELSCOPE", "true").lower() == "true")
    device: str = Field(default_factory=lambda: os.getenv("HYPERGRAPH_DEVICE", "cpu"))
    seed: int = Field(default=42)
    train_size: int = Field(default=40, ge=0)
    eval_size: int = Field(default=100, ge=1)
    batch_size: int = Field(default=4, ge=1)
    train_epochs: int = Field(default=2, ge=1)
    num_samples_m: int = Field(default=4, ge=1, description="Policy gradient Monte-Carlo topologies per update.")
    lr: float = Field(default=3e-4, gt=0.0)
    adversarial_agents: int = Field(default=0, ge=0, description="Number of faulty/adversarial agents for robustness tests.")
    llm: LLMConfig = Field(default_factory=LLMConfig)
    topology: TopologyConfig = Field(default_factory=TopologyConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        load_env_files()
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(), f, sort_keys=False, allow_unicode=True)
