from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class NodeEncoder:

    def __init__(
        self,
        model_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        use_modelscope: bool = True,
        dim: int = 384,
        backend: str = "auto",
    ) -> None:
        self.model_path = model_path
        self.dim = dim
        self.use_modelscope = use_modelscope
        self.backend = backend
        self.device = self._resolve_device(device)
        self._cache: Dict[str, torch.Tensor] = {}
        self._tokenizer = None
        self._model = None

        if backend != "hash":
            self._load_transformer()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _resolve_local_or_hub_path(self) -> str:
        p = Path(self.model_path)
        if p.is_dir() and (p / "config.json").is_file():
            logger.info("Using local NodeEncoder weights at %s", p)
            return str(p)

        if self.use_modelscope:
            try:
                from modelscope.hub.snapshot_download import snapshot_download

                ms_candidates = [
                    self.model_path,
                    "sentence-transformers/all-MiniLM-L6-v2",
                    "AI-ModelScope/all-MiniLM-L6-v2",
                ]
                for repo_id in dict.fromkeys(ms_candidates):
                    try:
                        local_dir = snapshot_download(repo_id)
                        if Path(local_dir).is_dir():
                            logger.info("Downloaded NodeEncoder from ModelScope: %s -> %s", repo_id, local_dir)
                            return local_dir
                    except Exception:
                        continue
            except ImportError:
                logger.debug("modelscope not installed; falling back to HuggingFace.")

        return self.model_path

    def _load_transformer(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        resolved = self._resolve_local_or_hub_path()
        self._tokenizer = AutoTokenizer.from_pretrained(resolved)
        self._model = AutoModel.from_pretrained(resolved).to(self.device)
        self._model.eval()
        self.dim = int(self._model.config.hidden_size)

    def _hash_encode_single(self, text: str) -> torch.Tensor:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split() or ["empty"]
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign
        t = torch.from_numpy(vec)
        return F.normalize(t, p=2, dim=-1)

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32, device=self.device)

        missing_indices: List[int] = []
        missing_texts: List[str] = []
        results: List[Optional[torch.Tensor]] = [None] * len(texts)

        for i, txt in enumerate(texts):
            key = txt if len(txt) <= 2048 else txt[:2048]
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                missing_indices.append(i)
                missing_texts.append(key)

        if missing_texts:
            if self.backend == "hash" or self._model is None:
                encoded = torch.stack([self._hash_encode_single(t) for t in missing_texts]).to(self.device)
            else:
                inputs = self._tokenizer(
                    missing_texts,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self._model(**inputs)
                token_emb = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
                pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                encoded = F.normalize(pooled, p=2, dim=-1)

            for idx, txt, emb in zip(missing_indices, missing_texts, encoded):
                emb_detached = emb.detach()
                if len(self._cache) < 8192:
                    self._cache[txt] = emb_detached
                results[idx] = emb_detached

        return torch.stack([r for r in results if r is not None], dim=0).to(self.device)

    def encode_one(self, text: str) -> torch.Tensor:
        return self.encode([text])[0]
