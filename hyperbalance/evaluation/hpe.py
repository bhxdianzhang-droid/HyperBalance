from __future__ import annotations

import asyncio
import math
from typing import Any, Dict, List

import numpy as np

from hyperbalance.config import ExperimentConfig
from hyperbalance.core.agents import domain_category
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.llm import AsyncLLMClient
from hyperbalance.core.sandbox import PythonSandbox
from hyperbalance.data.evaluators import evaluate_prediction
from hyperbalance.data.loader import BenchmarkSample
from hyperbalance.methods import build_method


def _make_counterfactual_outputs(sample: BenchmarkSample) -> tuple[str, str]:
    cat = domain_category(sample.dataset)
    if cat in {"qa", "math_mcqa"}:
        gold = sample.answer.strip().upper()
        choices = ["A", "B", "C", "D", "E"] if sample.dataset.lower() == "aqua" else ["A", "B", "C", "D"]
        wrong = next((c for c in choices if c != gold), "A")
        err_text = (
            f"After carefully checking the stem and eliminating alternatives, all evidence conclusively "
            f"points to option {wrong}. Final Answer: {wrong}"
        )
        ins_text = (
            f"Verified directly from core domain principles and strict elimination: the uniquely "
            f"correct choice is {gold}. Final Answer: {gold}"
        )
        return err_text, ins_text


    try:
        val = float(sample.answer)
        wrong_val = str(int(val + 17) if abs(val - round(val)) < 1e-6 else round(val * 1.5 + 3.0, 2))
    except ValueError:
        wrong_val = "999999"

    err_text = (
        f"Re-evaluating the intermediate quantities with adjusted scaling gives {wrong_val}. "
        f"Therefore the exact value must be {wrong_val}.\nFinal Answer: {wrong_val}"
    )
    ins_text = (
        f"Cross-checked via exact algebraic equation and independent arithmetic verification: "
        f"the exact solution is {sample.answer}.\nFinal Answer: {sample.answer}"
    )
    return err_text, ins_text


async def run_hpe_causal_analysis(
    base_config: ExperimentConfig,
    samples: List[BenchmarkSample],
    llm: AsyncLLMClient,
    encoder: NodeEncoder,
    *,
    hyperedge_sizes: List[int] = (2, 3, 4, 5),
    compare_methods: List[str] = ("complete", "g_designer", "agentprune", "chain", "hyperbalance"),
    max_intervened_agents: int = 2,
) -> Dict[str, Any]:
    sandbox = PythonSandbox(timeout_s=5.0)
    size_results: List[Dict[str, Any]] = []
    sem = asyncio.Semaphore(6)


    for group_size in hyperedge_sizes:
        cfg = base_config.model_copy(deep=True)
        cfg.method = "hyperbalance"
        cfg.topology.ablation = "wo_dense_view"
        cfg.topology.top_k = max(1, min(group_size - 1, cfg.topology.num_agents - 1))
        cfg.topology.use_confidence_gating = False
        method = build_method("hyperbalance", cfg, llm, encoder)
        method.eval_mode()

        async def _eval_size_sample(s: BenchmarkSample) -> tuple[int, float, float]:
            async with sem:
                ep_orig = await method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point)
                y_orig, _ = evaluate_prediction(
                    s.dataset, ep_orig.final_answer, s.answer, test_code=s.test_code, entry_point=s.entry_point, prompt=s.question, sandbox=sandbox
                )
                err_txt, ins_txt = _make_counterfactual_outputs(s)

                edges = ep_orig.topology_summary.get("hyperedges", [])
                n_agents = cfg.topology.num_agents
                degrees = [max(1, sum(1 for e in edges if i in e)) for i in range(n_agents)]
                target_agents = list(range(min(max_intervened_agents, n_agents)))

                err_tasks = [
                    method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point, interventions={ai: err_txt})
                    for ai in target_agents
                ]
                ins_tasks = [
                    method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point, interventions={ai: ins_txt})
                    for ai in target_agents
                ]
                err_eps, ins_eps = await asyncio.gather(asyncio.gather(*err_tasks), asyncio.gather(*ins_tasks))

                e_terms, i_terms = [], []
                for ai, ep_e, ep_i in zip(target_agents, err_eps, ins_eps):
                    y_e, _ = evaluate_prediction(s.dataset, ep_e.final_answer, s.answer, test_code=s.test_code, entry_point=s.entry_point, prompt=s.question, sandbox=sandbox)
                    y_i, _ = evaluate_prediction(s.dataset, ep_i.final_answer, s.answer, test_code=s.test_code, entry_point=s.entry_point, prompt=s.question, sandbox=sandbox)
                    w = 1.0 / math.sqrt(degrees[ai])
                    e_terms.append(w * float(y_e != y_orig or (y_orig and not y_e)))
                    i_terms.append(w * float(y_i != y_orig))
                return int(y_orig), float(np.mean(e_terms)), float(np.mean(i_terms))

        rows = await asyncio.gather(*[_eval_size_sample(s) for s in samples])
        orig_correct_list = [r[0] for r in rows]
        err_hpe_scores = [r[1] for r in rows]
        ins_hpe_scores = [r[2] for r in rows]

        size_results.append(
            {
                "hyperedge_size": group_size,
                "accuracy_pct": round(float(np.mean(orig_correct_list)) * 100.0, 2),
                "error_hpe_pct": round(float(np.mean(err_hpe_scores)) * 100.0, 2),
                "insight_hpe_pct": round(float(np.mean(ins_hpe_scores)) * 100.0, 2),
            }
        )


    method_results: List[Dict[str, Any]] = []
    for m_name in compare_methods:
        cfg = base_config.model_copy(deep=True)
        cfg.method = m_name
        method = build_method(m_name, cfg, llm, encoder)
        method.eval_mode()

        async def _eval_method_sample(s: BenchmarkSample) -> tuple[int, float, float]:
            async with sem:
                ep_orig = await method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point)
                y_orig, _ = evaluate_prediction(s.dataset, ep_orig.final_answer, s.answer, test_code=s.test_code, entry_point=s.entry_point, prompt=s.question, sandbox=sandbox)
                err_txt, ins_txt = _make_counterfactual_outputs(s)

                ep_e, ep_i = await asyncio.gather(
                    method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point, interventions={0: err_txt}),
                    method.solve(s.question, sample_id=s.sample_id, entry_point=s.entry_point, interventions={0: ins_txt}),
                )
                y_e, _ = evaluate_prediction(s.dataset, ep_e.final_answer, s.answer, test_code=s.test_code, entry_point=s.entry_point, prompt=s.question, sandbox=sandbox)
                y_i, _ = evaluate_prediction(s.dataset, ep_i.final_answer, s.answer, test_code=s.test_code, entry_point=s.entry_point, prompt=s.question, sandbox=sandbox)
                return int(y_orig), float(y_orig and not y_e), float((not y_orig) and y_i or (y_i and y_orig))

        m_rows = await asyncio.gather(*[_eval_method_sample(s) for s in samples])
        orig_accs = [r[0] for r in m_rows]
        err_flips = [r[1] for r in m_rows]
        ins_flips = [r[2] for r in m_rows]

        method_results.append(
            {
                "method": m_name,
                "accuracy_pct": round(float(np.mean(orig_accs)) * 100.0, 2),
                "error_propagation_pct": round(float(np.mean(err_flips)) * 100.0, 2),
                "insight_retention_pct": round(float(np.mean(ins_flips)) * 100.0, 2),
            }
        )

    return {
        "dataset": base_config.dataset,
        "num_samples": len(samples),
        "by_hyperedge_size": size_results,
        "by_method": method_results,
    }
