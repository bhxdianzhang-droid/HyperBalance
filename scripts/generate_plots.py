from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_summaries(results_dir: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    sdir = results_dir / "summaries"
    if not sdir.is_dir():
        return out
    for p in sorted(sdir.glob("*.json")):
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def plot_hpe_causal(results_dir: Path, out_path: Path) -> None:
    hpe_path = results_dir / "hpe_causal_analysis.json"
    if not hpe_path.is_file():
        return
    hpe = json.loads(hpe_path.read_text(encoding="utf-8"))
    by_size = hpe.get("by_hyperedge_size", [])
    by_method = hpe.get("by_method", [])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)

    if by_size:
        ks = [d["hyperedge_size"] for d in by_size]
        err = [d["error_hpe_pct"] for d in by_size]
        ins = [d["insight_hpe_pct"] for d in by_size]
        acc = [d["accuracy_pct"] for d in by_size]
        x = np.arange(len(ks))
        w = 0.34
        axes[0].bar(x - w / 2, err, w, color="#ef4444", alpha=0.85, label="Error Injection HPE (%)")
        axes[0].bar(x + w / 2, ins, w, color="#3b82f6", alpha=0.85, label="Insight Injection HPE (%)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"k={k}" for k in ks], fontsize=10, fontweight="bold")
        axes[0].set_ylabel("THPE (%)", fontsize=10, fontweight="bold")
        axes[0].set_title("(a) Asymmetric Error vs. Insight Propagation", fontsize=11, fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.3)

        ax2 = axes[0].twinx()
        ax2.plot(x, acc, color="#0f766e", marker="o", linewidth=2.2, linestyle="--", label="Task Accuracy (%)")
        ax2.set_ylabel("Accuracy (%)", fontsize=10, color="#0f766e", fontweight="bold")
        axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
        ax2.legend(loc="lower right", frameon=False, fontsize=8.5)

    if by_method:
        names = [d["method"] for d in by_method]
        err = [d["error_propagation_pct"] for d in by_method]
        ins = [d["insight_retention_pct"] for d in by_method]
        acc = [d["accuracy_pct"] for d in by_method]
        x = np.arange(len(names))
        w = 0.34
        axes[1].bar(x - w / 2, err, w, color="#f43f5e", alpha=0.85, label="Error Contamination (%) ↓")
        axes[1].bar(x + w / 2, ins, w, color="#0ea5e9", alpha=0.85, label="Insight Retention (%) ↑")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=9)
        axes[1].set_ylabel("Propagation / Retention (%)", fontsize=10, fontweight="bold")
        axes[1].set_ylim(0, 118)
        axes[1].set_title("(b) Topology Reliability Trade-off", fontsize=11, fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.3)

        ax2 = axes[1].twinx()
        ax2.plot(x, acc, color="#7c3aed", marker="*", markersize=10, linewidth=2.2, label="Accuracy (%)")
        ax2.set_ylabel("Accuracy (%)", fontsize=10, color="#7c3aed", fontweight="bold")
        ax2.set_ylim(88.5, 97.0)
        axes[1].legend(loc="upper center", ncol=2, frameon=False, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_comparison(summaries: Dict[str, dict], benchmarks: List[str], out_path: Path) -> None:
    methods = [
        ("vanilla", "Vanilla", "#94a3b8"),
        ("cot", "CoT", "#64748b"),
        ("complete", "Complete", "#f59e0b"),
        ("g_designer", "G-Designer", "#3b82f6"),
        ("agentprune", "AgentPrune", "#06b6d4"),
        ("agentdropout", "AgentDropout", "#8b5cf6"),
        ("hyperbalance", "HyperBalance", "#7c3aed"),
    ]
    present_b = [b for b in benchmarks if f"{b}_hyperbalance" in summaries]
    if not present_b:
        return

    labels = [b.upper() for b in present_b] + ["Avg."]
    x = np.arange(len(labels))
    width = 0.11

    fig, ax = plt.subplots(figsize=(14, 5.2), dpi=220)
    for idx, (m_key, m_label, color) in enumerate(methods):
        vals = [summaries.get(f"{b}_{m_key}", {}).get("accuracy_pct", np.nan) for b in present_b]
        valid = [v for v in vals if not np.isnan(v)]
        if not valid:
            continue
        vals.append(float(np.mean(valid)))
        offset = (idx - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        if m_key == "hyperbalance":
            for b_rect, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        b_rect.get_x() + b_rect.get_width() / 2,
                        v + 0.8,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        fontweight="bold",
                        color="#4c1d95",
                    )

    ax.set_ylabel("Accuracy / Pass@1 (%)", fontsize=11, fontweight="bold")
    ax.set_title("HyperBalance vs. Baselines across Reasoning, Math, ScienceQA, Code & MATH", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablations_and_math_pareto(summaries: Dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)


    abl_defs = [
        (None, "HyperBalance (Full)"),
        ("wo_distillation", "w/o Adaptive Distill."),
        ("wo_nuclear", "w/o SVT ||.||_*"),
        ("wo_vae", "w/o VAE"),
        ("wo_sparse_view", "w/o Sparse H_s"),
        ("wo_gating", "w/o Gating alpha_ij"),
        ("wo_dense_view", "w/o Dense H_d"),
    ]
    abl_ds = sorted({
        s["dataset"]
        for s in summaries.values()
        if s.get("method") == "hyperbalance" and s.get("ablation") == "wo_dense_view" and s.get("adversarial_agents", 0) == 0
    })
    labels, vals, toks = [], [], []
    for abl_key, lbl in abl_defs:
        matched = []
        for ds in abl_ds:
            tag = f"{ds}_hyperbalance" if abl_key is None else f"{ds}_hyperbalance_{abl_key}"
            if tag in summaries:
                matched.append(summaries[tag])
        if matched:
            labels.append(lbl)
            vals.append(float(np.mean([m["accuracy_pct"] for m in matched])))
            toks.append(float(np.mean([m["avg_total_tokens"] for m in matched])))
    if vals:
        colors = ["#7c3aed"] + ["#64748b"] * (len(vals) - 1)
        axes[0].barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
        for idx, (v, tk) in enumerate(zip(vals[::-1], toks[::-1])):
            axes[0].text(v + 0.35, idx, f"{v:.1f}% ({tk:.0f} tok)", va="center", fontsize=8, fontweight="bold")
        axes[0].set_xlim(max(0, min(vals) - 8), min(115, max(vals) + 16))
        ds_str = "+".join(d.upper() for d in abl_ds)
        axes[0].set_title(f"(a) Dual-View Ablation ({ds_str})", fontsize=11, fontweight="bold")
        axes[0].grid(axis="x", linestyle="--", alpha=0.35)


    methods = [
        ("complete", "Complete", "#f59e0b"),
        ("llm_debate", "LLM-Debate", "#f97316"),
        ("g_designer", "G-Designer", "#3b82f6"),
        ("agentprune", "AgentPrune", "#06b6d4"),
        ("agentdropout", "AgentDropout", "#6366f1"),
        ("hyperbalance", "HyperBalance", "#7c3aed"),
    ]
    m_offsets = {
        "g_designer": (8, -24),
        "llm_debate": (8, 8),
        "complete": (8, -26),
        "agentprune": (8, 4),
        "agentdropout": (-122, 6),
        "hyperbalance": (-145, 10),
    }
    mxs, mys = [], []
    for mk, ml, color in methods:
        s = summaries.get(f"math_{mk}")
        if not s:
            continue
        acc, tok = s["accuracy_pct"], s["avg_total_tokens"]
        mxs.append(acc)
        mys.append(tok)
        axes[1].scatter(
            acc,
            tok,
            s=340 if mk == "hyperbalance" else 170,
            c=color,
            marker="*" if mk == "hyperbalance" else "o",
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )
        dx, dy = m_offsets.get(mk, (6, 4))
        axes[1].annotate(
            f"{ml}\n({acc:.1f}%, {tok:.0f} tok)",
            (acc, tok),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if mk == "hyperbalance" else "normal",
            color="#4c1d95" if mk == "hyperbalance" else "#1e293b",
        )
    if mxs and mys:
        axes[1].set_xlim(min(mxs) - 0.35, max(mxs) + 0.55)
        axes[1].set_ylim(min(mys) - 900, max(mys) + 1200)
    axes[1].set_xlabel("MATH Accuracy (%) ↑", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Avg. Total Tokens per Problem ↓", fontsize=10, fontweight="bold")
    axes[1].set_title("(b) MATH-500 Efficiency–Accuracy Frontier", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--figures-dir", type=str, default="figures")
    p.add_argument("--benchmarks", nargs="+", default=["mmlu", "gsm8k", "scienceqa", "svamp", "aqua", "humaneval", "math"])
    args = p.parse_args()

    rdir = Path(args.results_dir)
    fdir = Path(args.figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    summaries = _load_summaries(rdir)
    plot_hpe_causal(rdir, fdir / "fig1_hpe_causal_analysis.png")
    plot_benchmark_comparison(summaries, args.benchmarks, fdir / "fig2_benchmark_comparison.png")
    plot_ablations_and_math_pareto(summaries, fdir / "fig3_ablations_and_math_pareto.png")
    print(f"[OK] Generated HyperBalance figures in {fdir}")


if __name__ == "__main__":
    main()
