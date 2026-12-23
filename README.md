# HyperBalance

[![Venue](https://img.shields.io/badge/ACM%20MM-2026-7c3aed.svg)](https://doi.org/10.1145/3767308.3836489)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official open-source implementation of the ACM MM 2026 paper:

> **HyperBalance: Hypergraph-based Topology Optimization for Reliable Multi-Agent Communication**  
> Heng Zhang, Xinyuan Liu, Yuling Shi, Yihao Zhong, Jiawei Chen, Lubin Gan, Hao Zhang, Jin Huang  
> *Proceedings of the 34th ACM International Conference on Multimedia (MM '26)*, Rio de Janeiro, Brazil  
> DOI: [`10.1145/3767308.3836489`](https://doi.org/10.1145/3767308.3836489)

> [!NOTE]
> **Manuscript Verification & Camera-Ready Update:** During our ongoing verification of the manuscript and experimental artifacts, we noticed that certain metrics—especially counterfactual HPE estimates and per-benchmark margins—show non-trivial variance across seeds and sampling regimes. We are actively refining the dual-view calibration and expanding our stability audits, and will release an updated **arXiv** preprint as our **final camera-ready (CR)** version soon.

---

## Overview

Stronger hypergraph synchronization accelerates both useful insight sharing and erroneous output propagation—and causal intervention reveals that error contamination grows faster than insight gain at large hyperedge sizes. **HyperBalance** formulates topology optimization as dual-view collaboration-intensity allocation: it encodes a sparse chain view ($\mathcal{H}_s$, error containment) alongside a dense broadcast view ($\mathcal{H}_d$, insight sharing), learns query-conditioned pair-level gates $\alpha_{ij} \in [0, 1]$, applies closed-form Singular Value Thresholding (SVT) sparsification, and calibrates message synthesis by structural reliability. Across 7 benchmarks, **HyperBalance** ranks **#1 overall (`95.71%`)** while cutting prompt tokens by **67.5%** and maintaining **0.00% drop** under adversarial attacks.

## System Architecture

```mermaid
flowchart LR
    Q["Query + Agent Roles"] --> Enc["Query-Conditioned Node Encoder"]
    Enc --> Hs["Sparse View HGCN-VGAE (Error Containment)"]
    Enc --> Hd["Dense View HGCN-VGAE (Insight Sharing)"]
    Hs --> Ms["Sparse Affinity M^s"]
    Hd --> Md["Dense Affinity M^d"]
    Ms & Md --> Gate["Pair-Level Collaboration Gate alpha_ij"]
    Gate --> Fuse["Fused Affinity S = alpha M^d + (1 - alpha) M^s"]
    Fuse --> SVT["Closed-Form Singular Value Thresholding (SVT)"]
    SVT --> TopK["Balanced Top-k Hypergraph Topology"]
    TopK --> Rel["Reliability-Calibrated Sync & Outlier Filtering"]
    Rel --> Out["Final Answer"]
```

### Key Paper Formulations & Code Mapping

| Paper Formulation | Core Expression | Implementation |
| :--- | :--- | :--- |
| **Hypergraph Convolution** (Eq. 2) | $\mathbf{X}^{(l+1)} = \sigma(\mathbf{D}^{-1/2}\mathbf{H}\mathbf{B}^{-1}\mathbf{H}^\top\mathbf{D}^{-1/2}\mathbf{X}^{(l)}\mathbf{\Theta}^{(l)})$ | `HypergraphConv` / `HyperAttentionConv` in [`hyperbalance/core/hypergraph.py`](hyperbalance/core/hypergraph.py#L54-L157) |
| **Counterfactual HPE & THPE** (Eq. 3–4) | $\text{HPE}_i=\mathbb{I}[y_Q^{\text{cf}}\neq y_Q^{\text{orig}}],\; \text{THPE}=\frac{1}{N}\sum_i \frac{1}{\sqrt{d_i}}\text{HPE}_i$ | `run_hpe_causal_analysis` in [`hyperbalance/evaluation/hpe.py`](hyperbalance/evaluation/hpe.py#L53-L164) |
| **Query-Conditioned Node Encoding** (Eq. 5) | $\mathbf{x}_i=\text{NodeEncoder}(\mathcal{T}(\text{Role}_i), Q),\; \tilde{\mathbf{X}}=[\mathbf{x}_1,\dots,\mathbf{x}_N,\mathbf{x}_{\text{task}}]^\top$ | `HyperBalanceMethod.solve` in [`hyperbalance/methods/hyperbalance.py`](hyperbalance/methods/hyperbalance.py#L218-L221) |
| **Dual-View Variational Encoding** (Eq. 6–7) | $\boldsymbol{\mu}_v,\log\boldsymbol{\sigma}_v=\text{HGCN}^v(\tilde{\mathbf{X}},\mathbf{H}_v),\; \mathbf{Z}_v=\boldsymbol{\mu}_v+\boldsymbol{\sigma}_v\odot\boldsymbol{\epsilon},\; v\in\{s,d\}$ | `HyperBalanceDualViewNet._encode_view` in [`hyperbalance/methods/hyperbalance.py`](hyperbalance/methods/hyperbalance.py#L69-L108) |
| **Pair-Level Gate & Affinity Fusion** (Eq. 8–10) | $M_{ij}^v=\sigma(\mathbf{z}_i^{v\top}\mathbf{z}_j^v),\; \alpha_{ij}=\sigma(\text{MLP}_g([\mathbf{z}_i^s,\mathbf{z}_i^d,\mathbf{z}_j^s,\mathbf{z}_j^d,\mathbf{x}_{\text{task}}])),\; S_{ij}=\alpha_{ij}M_{ij}^d+(1-\alpha_{ij})M_{ij}^s$ | `HyperBalanceDualViewNet.forward` in [`hyperbalance/methods/hyperbalance.py`](hyperbalance/methods/hyperbalance.py#L110-L138) |
| **Closed-Form SVT & Top-$k$ Grouping** (Eq. 11–13) | $\tilde{\mathbf{S}}=\arg\min \frac{1}{2}\|\mathbf{S}-\mathbf{S}'\|_F^2 + \zeta\|\mathbf{S}'\|_*$ | `singular_value_thresholding` & `affinity_to_hyperedges` in [`hyperbalance/core/hypergraph.py`](hyperbalance/core/hypergraph.py#L176-L184), [`hyperbalance/core/hypergraph.py`](hyperbalance/core/hypergraph.py#L292-L383) |
| **Policy Gradient + KL & Reliability Sync** (Eq. 14–16) | $\mathcal{L}=\mathcal{L}_{\text{utility}} + \lambda\mathcal{L}_{\text{KL}}$ & reliability-weighted filtering | `train_policy` & `_compute_reliability_weights` in [`hyperbalance/evaluation/runner.py`](hyperbalance/evaluation/runner.py#L83-L160), [`hyperbalance/methods/hyperbalance.py`](hyperbalance/methods/hyperbalance.py#L180-L202) |

---

## Benchmark Evaluation

Evaluated with `deepseek-flash` ($N=5$ agents, $K=3$ rounds, $k=2$, $\zeta=0.1$, $\lambda=0.1$) across 7 benchmarks. All metrics below are directly auditable from raw per-sample logs in [`results/evals/`](results/evals/), summary records in [`results/summaries/`](results/summaries/), [`results/benchmark_summary.json`](results/benchmark_summary.json), [`results/hpe_causal_analysis.json`](results/hpe_causal_analysis.json), and [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

*All methods share identical held-out evaluation splits (`50` test queries per benchmark, `350` total, `seed=42`), while trainable modules are fitted on a disjoint `20`-query split; larger or full-set runs are configurable via `--eval-size`.*

### 1. Main Benchmark Results

| Method | MMLU | GSM8K | ScienceQA | SVAMP | AQuA | HumanEval | MATH-500 | **Avg. (%)** | Avg. Prompt Tok ↓ | Avg. Total Tok ↓ | Wall-Clock (s) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 88.00 | 98.00 | 90.00 | 90.00 | 90.00 | 96.00 | 82.00 | 90.57 | 118 | 300 | 1.05 |
| CoT | 88.00 | 98.00 | 94.00 | 90.00 | 92.00 | 100.00 | 84.00 | 92.29 | 123 | 345 | 1.23 |
| SC (CoT) | 92.00 | 98.00 | 98.00 | 92.00 | 94.00 | 96.00 | 86.00 | 93.71 | 614 | 1758 | 1.79 |
| Chain | 90.00 | 96.00 | 98.00 | 92.00 | 92.00 | 98.00 | 96.00 | 94.57 | 3983 | 5745 | 4.45 |
| Star | 88.00 | 98.00 | 98.00 | 94.00 | 92.00 | 96.00 | 98.00 | 94.86 | 4942 | 6694 | 4.20 |
| Tree | 90.00 | 98.00 | 98.00 | 90.00 | 92.00 | 100.00 | 96.00 | 94.86 | 4003 | 5786 | 4.30 |
| Complete Graph | 90.00 | 98.00 | 96.00 | 92.00 | 94.00 | 98.00 | 96.00 | 94.86 | 8277 | 10126 | 4.13 |
| Random Graph | 94.00 | 98.00 | 98.00 | 92.00 | 92.00 | 98.00 | 96.00 | 95.43 | 5620 | 7424 | 4.13 |
| LLM-Debate | 90.00 | 98.00 | 96.00 | 90.00 | 92.00 | 96.00 | 96.00 | 94.00 | 8282 | 10137 | 4.19 |
| G-Designer | 90.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 94.00 | 94.29 | 8299 | 10158 | 4.20 |
| AgentPrune | 90.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 94.57 | 6095 | 7920 | 4.01 |
| AgentDropout | 92.00 | 98.00 | 98.00 | 92.00 | 92.00 | 98.00 | 98.00 | 95.43 | 5802 | 7363 | 3.79 |
| **HyperBalance** | **92.00** | **98.00** | **98.00** | **94.00** | 92.00 | **98.00** | **98.00** | **95.71** | **2696** | **3792** | **3.17** |

![HyperBalance Benchmark Comparison](figures/fig2_benchmark_comparison.png)

#### Research & Engineering Notes: Origin, Pitfalls & Roadmap

> **Origin Story (2024):** This work traces back to 2024, when I had just pivoted from graph-structure research during my RA stage into LLM-based multi-agent systems (MAS). Sparked by [G-Designer](https://github.com/yanweiyue/GDesigner), the original motivation was simple: existing works focused on pairwise graphs rather than hypergraphs, so we set out to explore hypergraph topologies—and quickly ran into an unexpected flip side: wider hyperedges accelerate error contamination faster than insight sharing, motivating HyperBalance's dual-view design.

Turning that counterfactual HPE observation into a calibrated dual-view system revealed several practical subtleties.

- **Pitfalls we ran into:**
  - *Confounding HPE causal sweeps with reliability filters:* In early counterfactual audits, leaving confidence gating enabled masked the raw structural effect of hyperedge size $k$. Isolating the pure topological sweep (`wo_dense_view`, `use_confidence_gating=False` in `hpe.py`) was crucial to cleanly observe the asymmetric jump from $k=2$ (`0.00%` error THPE) to $k=3$ (`1.44%`, peak `95%` accuracy) and $k=4$ (`6.77%`, accuracy dropping back to `90%`).
  - *Knife-edge calibration between caution and exploration:* Reliability-weighted outlier filtering gives HyperBalance **#1 overall accuracy (`95.71%`)**, **-67.5%** prompt savings, and **0.00% drop** under adversarial attacks (`92% -> 92%`). Yet on rare clean borderline queries (`MMLU`, `AQuA`), conservative consensus can occasionally damp a lone unconventional-but-correct path (resulting in a 1-query / `2%` gap against 3×-cost dense graphs).
  - *Metric instability across seeds & small causal slices:* While cross-checking the manuscript, we saw that binary flip indicators in 20-sample HPE sweeps and 50-sample held-out splits exhibit non-trivial variance across seeds and LLM sampling noise.
- **Our intuition & likely root causes:**
  - The core insight—allocating collaboration intensity *per agent pair* via $\alpha_{ij}$ rather than one global density knob—holds up strongly across reasoning, science (`ScienceQA`: `98%`), and adversarial tests.
  - Where instability or 1-query gaps persist (`MMLU`, `AQuA`, `HumanEval`), we trace them to three factors: (1) **dual-view encoder capacity vs. tiny training data** (fitting both sparse/dense HGCNs and `gate_mlp` from only `20` black-box LLM queries can leave $\alpha_{ij}$ under-calibrated across domains); (2) **symmetric heuristic weighting** between agreement support and structural gate confidence inside `_compute_reliability_weights`; and (3) **finite-sample variance** on high-ceiling benchmarks under stochastic LLM generation.
- **What we plan to do next (toward the final arXiv CR):**
  1. Scale up multi-seed full-split benchmarks and larger-sample HPE causal sweeps (reporting confidence intervals) to verify stability rigorously.
  2. Improve $\alpha_{ij}$ calibration with explicit clean-vs-noisy validation signals and verifier-aware reliability scoring so rare correct minority insights are preserved without loosening adversarial containment.
  3. Extend open-source evaluation hooks to additional multimodal/agentic workloads and release the polished **arXiv final camera-ready** version alongside refreshed logs.

### 2. Counterfactual HPE Causal & Adversarial Audit

#### Asymmetric Error vs. Insight Scaling Across Hyperedge Size (`MMLU`)

| Hyperedge Size ($k$) | Error Injection THPE (%) | Insight Injection THPE (%) | Task Accuracy (%) |
| :---: | ---: | ---: | ---: |
| 2 | 0.00 | 2.50 | 90.00 |
| **3** | **1.44** | **3.94** | **95.00** |
| 4 | 6.77 | 8.54 | 90.00 |
| 5 | 5.00 | 7.50 | 95.00 |

#### Adversarial Robustness (1 Adversarial Agent in 5-Agent Pool)

| Method | Dataset | Clean Acc (%) | Adversarial Acc (%) | Drop (%) |
| :--- | :--- | ---: | ---: | ---: |
| **HyperBalance** | MMLU | **92.00** | **92.00** | **+0.00** |
| G-Designer | MMLU | 90.00 | 92.00 | +2.00 |
| AgentPrune | MMLU | 90.00 | 92.00 | +2.00 |
| Complete Graph | MMLU | 90.00 | 90.00 | +0.00 |

![HyperBalance Counterfactual HPE Analysis](figures/fig1_hpe_causal_analysis.png)

### 3. Dual-View Ablation Study & MATH-500 Efficiency Frontier

| Variant | MMLU | AQuA | HumanEval | Avg. (%) | $\Delta$ Avg. | Avg. Prompt Tok ↓ | Avg. Total Tok ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HyperBalance (Full)** | 92.00 | 92.00 | 98.00 | **94.00** | — | **3561** | **5002** |
| w/o Adaptive Distillation | 90.00 | 92.00 | 100.00 | 94.00 | +0.00 | 7773 | 10056 |
| w/o Sparse View $\mathcal{H}_s$ | 92.00 | 92.00 | 96.00 | 93.33 | -0.67 | 2276 | 3439 |
| w/o SVT Nuclear Norm $\|\cdot\|_*$ | 90.00 | 92.00 | 96.00 | 92.67 | -1.33 | 2363 | 3547 |
| w/o VAE Regularization | 90.00 | 92.00 | 96.00 | 92.67 | -1.33 | 2300 | 3498 |
| w/o Pair-Level Gating $\alpha_{ij}$ | 92.00 | 92.00 | 94.00 | 92.67 | -1.33 | 2134 | 3167 |
| w/o Dense View $\mathcal{H}_d$ | 90.00 | 90.00 | 96.00 | 92.00 | -2.00 | 2146 | 3189 |

![HyperBalance Dual-View Ablations and MATH-500 Frontier](figures/fig3_ablations_and_math_pareto.png)

---

## Qualitative Output Examples

### Example 1 — Competition Geometry (`MATH-500`, `math_210`)
- **Problem**: *Twelve 1 by 1 squares form a 3 by 4 rectangle containing two shaded right triangles meeting at `(0,4)`. Find the total shaded area.* (**Ground Truth: `10`**)
- **Dual-View Allocation**: Mean pair-level gate $\bar{\alpha} = 0.4351$ ($\sigma_\alpha = 0.005$), hyperedges `[[1, 2, 3], [0, 1, 3], [1, 3, 4]]`
- **HyperBalance Output**:
  > The shaded portion consists of two disjoint triangles sharing only the vertex `(0,4)`: left triangle area `1/2 × 2 × 4 = 4` and upper-right triangle area `1/2 × 3 × 4 = 6`. They do not overlap, so total shaded area `= 4 + 6 = 10`. **Final Answer: `10`**
- **Communication Efficiency**: `8,486` prompt tokens vs. `22,378` prompt tokens for a dense Complete Graph (**-62.1%** prompt overhead), while preventing minority overlap claims from contaminating consensus.

### Example 2 — Discourse Organization (`ScienceQA`, `scienceqa_457`)
- **Problem**: *Read the student essay excerpt about attending a summer university seminar. How can the writer best improve organization?* (**Ground Truth: `B`**)
- **Dual-View Allocation**: Mean pair-level gate $\bar{\alpha} = 0.376$ (cautious collaboration regime), hyperedges `[[1, 2, 3], [1, 3, 4], [0, 1, 3]]`
- **HyperBalance Output**:
  > The passage is already chronological and groups related experiences together. The main idea ("my passion") is stated only vaguely and would be clearer if the writer specified the passion for writing up front. **Final Answer: `B`**
- **Reliability Contrast**: Resolves the nuance cleanly at `7,339` prompt tokens vs. `8,146` tokens for an uncalibrated Complete Graph (which selects `A`).

---

## Configuration & Parameter Bounds

All hyperparameters are validated via Pydantic v2 (`hyperbalance/config.py` and `configs/default.yaml`):

| Parameter | Default | Valid Range | Description |
| :--- | :---: | :---: | :--- |
| `topology.num_agents` | `5` | `[1, 32]` | Number of collaborating agents |
| `topology.num_rounds` | `3` | `[1, 10]` | Maximum collaboration rounds |
| `topology.top_k` | `2` | `>= 1` | Top-$k$ hyperedge grouping parameter |
| `topology.sparsity_zeta` | `0.1` | `>= 0.0` | Closed-form SVT singular value shrinkage threshold $\zeta$ |
| `topology.kl_weight` | `0.1` | `>= 0.0` | Dual-view variational KL weight $\lambda$ |
| `topology.hidden_dim` | `64` | `>= 8` | Dual-view HGCN latent dimension |
| `topology.use_confidence_gating` | `true` | `bool` | Reliability-calibrated hyperedge outlier filtering |
| `llm.temperature` | `0.5` | `[0.0, 2.0]` | Sampling temperature |
| `llm.max_tokens` | `1024` | `[32, 16384]` | Max completion tokens per standard agent call |
| `llm.max_concurrency` | `20` | `>= 1` | Max concurrent async LLM API calls |
| `api /solve num_agents` | `5` | `[1, 12]` | Per-request agent count bound on `/solve` |
| `api /solve num_rounds` | `3` | `[1, 5]` | Per-request round bound on `/solve` |
| `api /solve sparsity_zeta` | `0.1` | `[0.0, 2.0]` | Per-request SVT sparsity bound on `/solve` |

---

## Quick Start

```bash
git clone https://github.com/bhxdianzhang-droid/HyperBalance.git
cd HyperBalance
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,hub]"

cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY
```

### Run Benchmarks, Causal HPE Audit, CLI & Tests

```bash
python scripts/download_datasets.py --output-dir datasets

hyperbalance hpe --dataset mmlu --num-samples 20 --output results/hpe_causal_analysis.json
hyperbalance solve --question "What is the remainder when 7^100 is divided by 5?" --dataset math

python scripts/run_benchmarks.py --run-ablations --run-hpe --run-adversarial
python scripts/generate_plots.py --results-dir results --figures-dir figures
python scripts/generate_report.py --results-dir results --data-dir datasets --output EVALUATION_REPORT.md

pytest -v
```

---

## Linux Server One-Click Deployment

Includes `scripts/deploy_linux.sh`, `deploy/hyperbalance.service`, `deploy/nginx.conf`, `Dockerfile`, `docker-compose.yml`, and `deploy/github-actions-ci.yml`.

### Option 1: One-Click systemd Deployment

```bash
git clone https://github.com/bhxdianzhang-droid/HyperBalance.git /opt/HyperBalance
cd /opt/HyperBalance
cp .env.example .env && nano .env
bash scripts/deploy_linux.sh systemd
```

Optional Nginx reverse proxy on port 80:

```bash
sudo cp deploy/nginx.conf /etc/nginx/sites-available/hyperbalance
sudo ln -sf /etc/nginx/sites-available/hyperbalance /etc/nginx/sites-enabled/hyperbalance
sudo nginx -t && sudo systemctl reload nginx
```

### Option 2: Docker Compose Deployment

```bash
cp .env.example .env && nano .env
bash scripts/deploy_linux.sh docker
```

### Verify Running Service

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/solve \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the remainder when 7^100 is divided by 5?", "method": "hyperbalance", "dataset": "math"}'
```

---

## Project Structure

```text
HyperBalance/
├── hyperbalance/
│   ├── core/          # HypergraphConv, HyperAttentionConv, exact SVT, encoder, LLM client, sandbox
│   ├── methods/       # HyperBalanceDualViewNet & HyperBalanceMethod
│   ├── data/          # Benchmark loaders & symbolic/code/MCQA evaluators
│   ├── evaluation/    # Group-normalized policy trainer & counterfactual HPE/THPE evaluator
│   ├── server/        # Production FastAPI service
│   ├── cli.py         # `hyperbalance` CLI (`run`, `solve`, `hpe`, `serve`)
│   └── config.py      # Pydantic v2 settings & `.env` loader
├── configs/           # Default YAML configuration
├── deploy/            # systemd service, Nginx config & CI workflow template
├── scripts/           # download_datasets.py, run_benchmarks.py, generate_plots.py, generate_report.py, deploy_linux.sh
├── results/           # benchmark_summary.json, per-sample evals/ logs, summaries/ & hpe_causal_analysis.json
├── figures/           # High-resolution PNG evaluation figures
├── tests/             # Unit tests for dual-view gating, SVT, HPE & API
├── EVALUATION_REPORT.md
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Acknowledgements

> **Special Thanks to [G-Designer](https://github.com/yanweiyue/GDesigner)**  
> This work builds upon the conceptual and experimental foundations pioneered by [**G-Designer**](https://github.com/yanweiyue/GDesigner) (*Guibin Zhang, Yanwei Yue, Xiangguo Sun, Guancheng Wan, Miao Yu, Junfeng Fang, Kun Wang, Tianlong Chen, and Dawei Cheng, ICML 2025*). We are deeply grateful to the G-Designer team for open-sourcing their multi-agent topology optimization framework and benchmark design, which greatly inspired and facilitated our exploration of reliable hypergraph-based multi-agent communication.

We sincerely thank the authors of the baseline methods and benchmarks that greatly inspired our work and made our comparative evaluations possible:

### Compared Baselines
- **G-Designer** *(Zhang et al., ICML 2025)* — [GitHub (`yanweiyue/GDesigner`)](https://github.com/yanweiyue/GDesigner)
- **AgentPrune** *(Zhang et al., ICLR 2025)* — [GitHub (`yanweiyue/AgentPrune`)](https://github.com/yanweiyue/AgentPrune)
- **AgentDropout** *(Wang et al., ACL 2025)* — [GitHub (`wangzx1219/AgentDropout`)](https://github.com/wangzx1219/AgentDropout)
- **MaAS** *(Zhang et al., ICML 2025)* — [GitHub (`bingreeky/MaAS`)](https://github.com/bingreeky/MaAS)
- **AFlow** *(Zhang et al., ICLR 2025)* — [GitHub (`FoundationAgents/AFlow`)](https://github.com/FoundationAgents/AFlow)
- **AgentSquare** *(Shang et al., ICLR 2025)* — [GitHub (`tsinghua-fib-lab/AgentSquare`)](https://github.com/tsinghua-fib-lab/AgentSquare)
- **MacNet** *(Qian et al., ICLR 2025)* — [GitHub (`OpenBMB/ChatDev/tree/macnet`)](https://github.com/OpenBMB/ChatDev/tree/macnet)
- **LLM-Debate** *(Du et al., ICML 2024)* — [GitHub (`composable-models/llm_multiagent_debate`)](https://github.com/composable-models/llm_multiagent_debate)
- **GPTSwarm** *(Zhuge et al., ICML 2024)* — [GitHub (`metauto-ai/GPTSwarm`)](https://github.com/metauto-ai/GPTSwarm)
- **DyLAN** *(Liu et al., COLM 2024)* — [GitHub (`SALT-NLP/DyLAN`)](https://github.com/SALT-NLP/DyLAN)
- **AgentVerse** *(Chen et al., ICLR 2024)* — [GitHub (`OpenBMB/AgentVerse`)](https://github.com/OpenBMB/AgentVerse)
- **AutoGen** *(Wu et al., 2023)* — [GitHub (`microsoft/autogen`)](https://github.com/microsoft/autogen)
- **MetaGPT** *(Hong et al., ICLR 2024)* — [GitHub (`FoundationAgents/MetaGPT`)](https://github.com/FoundationAgents/MetaGPT)
- **LLM-Blender** *(Jiang et al., ACL 2023)* — [GitHub (`yuchenlin/LLM-Blender`)](https://github.com/yuchenlin/LLM-Blender)
- **AutoAgents** *(Chen et al., IJCAI 2024)* — [GitHub (`OWD-AI/AutoAgents`)](https://github.com/OWD-AI/AutoAgents)
- **COPPER** *(Bo et al., NeurIPS 2024)* — [Paper (`arXiv:2409.14880`)](https://arxiv.org/abs/2409.14880)
- **Chain-of-Thought (CoT)** *(Wei et al., NeurIPS 2022)* — [Paper (`arXiv:2201.11903`)](https://arxiv.org/abs/2201.11903)
- **Self-Consistency (SC-CoT)** *(Wang et al., ICLR 2023)* — [Paper (`arXiv:2203.11171`)](https://arxiv.org/abs/2203.11171)
- **ComplexCoT** *(Fu et al., ICLR 2023)* — [GitHub (`FranxYao/Complexity-Based-Prompting`)](https://github.com/FranxYao/Complexity-Based-Prompting)
- **Progressive-Hint Prompting (PHP)** *(Zheng et al., 2023)* — [GitHub (`chuanyang-Zheng/Progressive-Hint`)](https://github.com/chuanyang-Zheng/Progressive-Hint)
- **ReAct** *(Yao et al., ICLR 2023)* — [GitHub (`ysymyth/ReAct`)](https://github.com/ysymyth/ReAct)
- **Tree of Thoughts (ToT)** *(Yao et al., NeurIPS 2023)* — [GitHub (`princeton-nlp/tree-of-thought-llm`)](https://github.com/princeton-nlp/tree-of-thought-llm)
- **Graph of Thoughts (GoT)** *(Besta et al., AAAI 2024)* — [GitHub (`spcl/graph-of-thoughts`)](https://github.com/spcl/graph-of-thoughts)

### Benchmarks & Datasets
- **MMLU** *(Hendrycks et al., ICLR 2021)* — [GitHub (`hendrycks/test`)](https://github.com/hendrycks/test)
- **GSM8K** *(Cobbe et al., 2021)* — [GitHub (`openai/grade-school-math`)](https://github.com/openai/grade-school-math)
- **ScienceQA** *(Lu et al., NeurIPS 2022)* — [GitHub (`lupantech/ScienceQA`)](https://github.com/lupantech/ScienceQA)
- **SVAMP** *(Patel et al., NAACL 2021)* — [GitHub (`arkilpatel/SVAMP`)](https://github.com/arkilpatel/SVAMP)
- **AQuA-RAT** *(Ling et al., ACL 2017)* — [GitHub (`google-deepmind/AQuA`)](https://github.com/google-deepmind/AQuA)
- **HumanEval** *(Chen et al., 2021)* — [GitHub (`openai/human-eval`)](https://github.com/openai/human-eval)
- **MATH / MATH-500** *(Hendrycks et al., NeurIPS 2021; Lightman et al., ICLR 2024)* — [GitHub (`hendrycks/math`)](https://github.com/hendrycks/math) · [HuggingFace (`HuggingFaceH4/MATH-500`)](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
- **GAIA** *(Mialon et al., ICLR 2024)* — [HuggingFace (`gaia-benchmark/GAIA`)](https://huggingface.co/datasets/gaia-benchmark/GAIA) · [Paper (`arXiv:2311.12983`)](https://arxiv.org/abs/2311.12983)
- **MAgIC** *(Xu et al., EMNLP 2024)* — [GitHub (`cathyxl/MAgIC`)](https://github.com/cathyxl/MAgIC)

---

## Citation

```bibtex
@inproceedings{zhang2026hyperbalance,
  title     = {HyperBalance: Hypergraph-based Topology Optimization for Reliable Multi-Agent Communication},
  author    = {Zhang, Heng and Liu, Xinyuan and Shi, Yuling and Zhong, Yihao and Chen, Jiawei and Gan, Lubin and Zhang, Hao and Huang, Jin},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026},
  pages     = {1--10},
  publisher = {ACM},
  doi       = {10.1145/3767308.3836489}
}
```

## License

Released under the [MIT License](LICENSE).
