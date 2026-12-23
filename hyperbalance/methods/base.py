from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from hyperbalance.config import ExperimentConfig
from hyperbalance.core.agents import LLMAgent, SummarizerAgent, domain_category, get_agent_pool
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient, TokenStats
from hyperbalance.data.evaluators import extract_math_answer, extract_mcqa_answer


@dataclass
class EpisodeResult:

    sample_id: str
    method: str
    dataset: str
    final_answer: str
    extracted_prediction: str = ""
    gold_answer: str = ""
    is_correct: bool = False
    stats: TokenStats = field(default_factory=TokenStats)
    wall_clock_s: float = 0.0
    topology_overhead_s: float = 0.0
    topology_summary: Dict[str, Any] = field(default_factory=dict)
    round_traces: List[Dict[str, Any]] = field(default_factory=list)
    evolution_ops: Dict[str, List[int]] = field(default_factory=dict)
    replication_stats: Dict[str, float] = field(default_factory=dict)

    log_prob: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None

    def to_record(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "method": self.method,
            "dataset": self.dataset,
            "is_correct": self.is_correct,
            "extracted_prediction": self.extracted_prediction,
            "gold_answer": self.gold_answer,
            "final_answer": self.final_answer,
            "tokens": self.stats.to_dict(),
            "wall_clock_s": round(self.wall_clock_s, 4),
            "topology_overhead_s": round(self.topology_overhead_s, 4),
            "topology_summary": self.topology_summary,
            "evolution_ops": self.evolution_ops,
            "replication_stats": self.replication_stats,
            "round_traces": self.round_traces,
        }


def approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    max_words = max(12, int(max_tokens / 1.3))
    words_all = text.split()
    if len(words_all) <= max_words:
        return text.strip()
    lines = text.splitlines()
    if len(lines) <= 1 or len(lines[0].split()) > max_words:
        return " ".join(words_all[:max_words]).strip() + " ..."
    kept_lines: List[str] = []
    word_count = 0
    for ln in lines:
        ln_words = len(ln.split())
        if word_count + ln_words > max_words and kept_lines:
            break
        kept_lines.append(ln)
        word_count += ln_words
    return "\n".join(kept_lines).strip() + "\n..."


def extract_candidate_signal(text: str, dataset: str) -> str:
    cat = domain_category(dataset)
    if cat == "code":
        if "[Internal Doctests]: PASSED" in text:
            return "CODE_DOCTEST_PASSED"
        if "[Internal Doctests]: FAILED" in text:
            m = re.search(r"\[Internal Doctests\]: FAILED \(([^)]+)\)", text)
            return f"CODE_DOCTEST_FAILED({m.group(1)[:80]})" if m else "CODE_DOCTEST_FAILED"
        if "```python" in text.lower():
            return "CODE_PROPOSED"
        return "DESIGN_NOTE"
    if cat in {"qa", "math_mcqa"}:
        choices = "ABCDE" if dataset.lower() == "aqua" else "ABCD"
        ans = extract_mcqa_answer(text, valid_choices=choices)
        return f"CHOICE={ans}" if ans else "UNDECIDED"
    ans = extract_math_answer(text)
    sb = "[Sandbox Verified Output]" in text
    if ans:
        return f"VAL={ans} (python-verified)" if sb else f"VAL={ans}"
    return "UNDECIDED"


def has_unanimous_consensus(outputs: Dict[int, str], dataset: str) -> Tuple[bool, str]:
    if not outputs:
        return False, ""
    sigs = [extract_candidate_signal(txt, dataset) for txt in outputs.values()]
    cat = domain_category(dataset)
    if cat == "code":
        passed = [i for i, txt in outputs.items() if "[Internal Doctests]: PASSED" in txt]
        return (len(passed) >= 2), ("CODE_DOCTEST_PASSED" if len(passed) >= 2 else "")
    norm_vals = []
    for s in sigs:
        if s == "UNDECIDED":
            return False, ""

        norm_vals.append(s.split(" (")[0].strip())
    if len(set(norm_vals)) == 1 and len(norm_vals) >= 3:
        return True, norm_vals[0]
    return False, ""


def consensus_margin(outputs: Dict[int, str], dataset: str) -> Tuple[bool, bool, bool]:
    if not outputs:
        return False, False, False
    unanimous, _ = has_unanimous_consensus(outputs, dataset)
    sigs = [extract_candidate_signal(txt, dataset) for txt in outputs.values()]
    has_sb = any("python-verified" in s for s in sigs)
    cat = domain_category(dataset)
    if cat == "code":
        passed = sum(1 for txt in outputs.values() if "[Internal Doctests]: PASSED" in txt)
        return unanimous, passed >= 2, passed >= 3
    norm_vals = [s.split(" (")[0].strip() for s in sigs if s != "UNDECIDED"]
    if not norm_vals:
        return False, False, False
    top_cnt = max(norm_vals.count(v) for v in set(norm_vals))
    supermaj = top_cnt >= max(3, len(outputs) - 1)
    return unanimous, supermaj, (unanimous and has_sb)


def select_distinct_representatives(
    outputs: Dict[int, str],
    roles: List[str],
    dataset: str,
    weights: Optional[List[float]] = None,
) -> Dict[str, str]:
    if not outputs:
        return {}
    best_by_sig: Dict[str, Tuple[float, str, str]] = {}
    for idx, txt in outputs.items():
        sig = extract_candidate_signal(txt, dataset)
        norm_sig = sig.split(" (")[0].strip()
        w = weights[idx] if (weights and idx < len(weights)) else 1.0
        bonus = 0.5 if ("python-verified" in sig or "PASSED" in sig) else 0.0
        score = w + bonus
        role = roles[idx] if idx < len(roles) else f"agent_{idx}"
        if norm_sig not in best_by_sig or score > best_by_sig[norm_sig][0]:
            best_by_sig[norm_sig] = (score, role, txt.strip())
    return {
        f"{role} [{sig}]": txt
        for sig, (_, role, txt) in sorted(best_by_sig.items(), key=lambda kv: kv[1][0], reverse=True)
    }


def distill_hyperedge_message(
    member_outputs: List[Tuple[str, str]],
    dataset: str,
    max_tokens: int = 140,
    member_weights: Optional[List[float]] = None,
    compact_mode: bool = True,
) -> str:
    if not member_outputs:
        return ""

    cat = domain_category(dataset)
    signals: Dict[str, List[str]] = {}
    verified_snippets: List[str] = []
    key_points: List[str] = []

    weights = member_weights if (member_weights and len(member_weights) == len(member_outputs)) else [1.0] * len(member_outputs)

    seen_sig_explained: set[str] = set()
    for (role, out), w in zip(member_outputs, weights):
        sig = extract_candidate_signal(out, dataset)
        norm_sig = sig.split(" (")[0].strip()
        signals.setdefault(sig, []).append(f"{role}(w={w:.2f})")
        if compact_mode and cat != "code" and norm_sig != "UNDECIDED" and norm_sig in seen_sig_explained and "python-verified" not in sig:
            continue
        seen_sig_explained.add(norm_sig)

        if cat == "code" and "```python" in out.lower():

            if "[Internal Doctests]: PASSED" in out or not verified_snippets:
                verified_snippets.insert(0, f"[{role}] {out.strip()}")
            else:
                verified_snippets.append(f"[{role}] {truncate_to_token_budget(out, 140)}")
        else:

            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            per_member_budget = max(75, (max_tokens - 40) // max(1, len(member_outputs)))
            if not compact_mode:
                snippet = truncate_to_token_budget(out, per_member_budget)
            else:

                important: List[str] = []
                for ln in lines:
                    if any(tag in ln for tag in ("[Sandbox Verified Output]", "[Sandbox Execution Error]", "Final Answer", "The answer is", "=")):
                        important.append(ln)
                if not important:
                    important = lines[:3] + (lines[-2:] if len(lines) > 3 else [])
                else:
                    if lines and lines[0] not in important:
                        important.insert(0, lines[0])
                    if lines and lines[-1] not in important:
                        important.append(lines[-1])
                dedup = list(dict.fromkeys(important))
                snippet = truncate_to_token_budget(" | ".join(dedup), per_member_budget)
            key_points.append(f"- {role} [{sig}]: {snippet}")

    consensus_parts = [f"{sig}: {', '.join(who)}" for sig, who in signals.items()]
    header = "Group Consensus Signals: " + "; ".join(consensus_parts)

    if cat == "code" and verified_snippets:
        body = verified_snippets[0]
        notes = "\n".join(key_points[:2])
        combined = f"{header}\n{body}" + (f"\nReview Notes:\n{notes}" if notes else "")
        return truncate_to_token_budget(combined, max(max_tokens, 600))

    combined = header + "\n" + "\n".join(key_points)
    return truncate_to_token_budget(combined, max_tokens)


class BaseMultiAgentMethod(ABC):

    name: str = "base"

    def __init__(
        self,
        config: ExperimentConfig,
        llm: AsyncLLMClient,
        encoder: NodeEncoder,
    ) -> None:
        self.config = config
        self.llm = llm
        self.encoder = encoder
        self.device = encoder.device
        self.dataset = config.dataset
        self.profiles = get_agent_pool(
            dataset=config.dataset,
            num_agents=config.topology.num_agents,
            adversarial_count=config.adversarial_agents,
        )
        self.agents = [
            LLMAgent(
                profile=p,
                llm=llm,
                dataset=config.dataset,
                enable_code_verification=config.topology.use_code_verification,
            )
            for p in self.profiles
        ]
        self.summarizer = SummarizerAgent(llm=llm, dataset=config.dataset)
        self._agent_embeddings: Optional[torch.Tensor] = None

    def get_agent_embeddings(self) -> torch.Tensor:
        if self._agent_embeddings is None:
            texts = [p.profile_text(self.config.llm.model) for p in self.profiles]
            self._agent_embeddings = self.encoder.encode(texts).to(self.device)
        return self._agent_embeddings

    def trainable_module(self) -> Optional[nn.Module]:
        return None

    def train_mode(self) -> None:
        mod = self.trainable_module()
        if mod is not None:
            mod.train()

    def eval_mode(self) -> None:
        mod = self.trainable_module()
        if mod is not None:
            mod.eval()

    def save_checkpoint(self, path: str) -> None:
        mod = self.trainable_module()
        if mod is not None:
            torch.save(mod.state_dict(), path)

    def load_checkpoint(self, path: str) -> None:
        mod = self.trainable_module()
        if mod is not None:
            state = torch.load(path, map_location=self.device, weights_only=True)
            mod.load_state_dict(state)

    @abstractmethod
    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        pass
