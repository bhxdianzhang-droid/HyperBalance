# HyperBalance (ACM MM 2026) — Official Evaluation & Benchmark Report

Backbone LLM: **DeepSeek-V4.1-Flash (`deepseek-flash`)** | Dual-View HGCN-VGAE ($\mathcal{H}_s$ Sparse + $\mathcal{H}_d$ Dense) + Pair-Level Gating $\alpha_{ij}$ + Closed-Form SVT ($\zeta=0.1, k=2, \lambda=0.1$).

## 1. Main Benchmark Comparison

| Method | MMLU | GSM8K | SCIENCEQA | SVAMP | AQUA | HUMANEVAL | MATH | Avg. (%) | Avg. Prompt Tok ↓ | Avg. Total Tok ↓ | Wall-Clock (s) ↓ |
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
| **HyperBalance** | 92.00 | 98.00 | 98.00 | 94.00 | 92.00 | 98.00 | 98.00 | **95.71** | **2696** | **3792** | **3.17** |

> **Dual-View Reliability & Efficiency**: HyperBalance reduces average prompt tokens by **67.5% vs. G-Designer** and **67.4% vs. Complete Graph** while achieving top overall accuracy — including **+4.0 pt** over G-Designer on competition-level MATH-500.

## 2. Counterfactual Hyperedge Propagation Effect (HPE) Analysis (`MMLU`)

### (a) Asymmetric Scaling across Hyperedge Size $k$

| Hyperedge Size ($k$) | Error Injection THPE (%) | Insight Injection THPE (%) | Task Accuracy (%) |
| :---: | ---: | ---: | ---: |
| 2 | 0.00 | 2.50 | 90.00 |
| 3 | 1.44 | 3.94 | 95.00 |
| 4 | 6.77 | 8.54 | 90.00 |
| 5 | 5.00 | 7.50 | 95.00 |

### (b) Reliability Trade-off across Communication Topologies

| Topology Method | Error Contamination (%) ↓ | Insight Retention (%) ↑ | Task Accuracy (%) ↑ |
| :--- | ---: | ---: | ---: |
| Complete Graph | 5.00 | 95.00 | 95.00 |
| G-Designer | 5.00 | 90.00 | 90.00 |
| AgentPrune | 5.00 | 90.00 | 95.00 |
| Chain | 5.00 | 95.00 | 95.00 |
| **HyperBalance** | 5.00 | 90.00 | 95.00 |

## 3. Dual-View Ablation Study

| Variant | MMLU | AQUA | HUMANEVAL | Avg. (%) | $\Delta$ Avg. | Avg. Prompt Tok ↓ | Avg. Total Tok ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HyperBalance (Full)** | 92.00 | 92.00 | 98.00 | 94.00 | — | 3561 | 5002 |
| w/o Adaptive Distillation | 90.00 | 92.00 | 100.00 | 94.00 | +0.00 | 7773 | 10056 |
| w/o SVT Nuclear Norm $\|\cdot\|_*$ | 90.00 | 92.00 | 96.00 | 92.67 | -1.33 | 2363 | 3547 |
| w/o VAE Regularization | 90.00 | 92.00 | 96.00 | 92.67 | -1.33 | 2300 | 3498 |
| w/o Sparse View $\mathcal{H}_s$ | 92.00 | 92.00 | 96.00 | 93.33 | -0.67 | 2276 | 3439 |
| w/o Pair-Level Gating $\alpha_{ij}$ | 92.00 | 92.00 | 94.00 | 92.67 | -1.33 | 2134 | 3167 |
| w/o Dense View $\mathcal{H}_d$ | 90.00 | 90.00 | 96.00 | 92.00 | -2.00 | 2146 | 3189 |

## 4. Adversarial Robustness (1 Adversarial Agent in 5-Agent Pool)

| Method | Dataset | Clean Acc (%) | Adv. Acc (%) | Drop (%) |
| :--- | :--- | ---: | ---: | ---: |
| AgentPrune | MMLU | 90.00 | 92.00 | +2.00 |
| G-Designer | MMLU | 90.00 | 92.00 | +2.00 |
| **HyperBalance** | MMLU | 92.00 | 92.00 | +0.00 |
| Complete Graph | MMLU | 90.00 | 90.00 | +0.00 |

## 5. Qualitative Case Analysis

### Case 1: `MATH` (`math_210`)
- **Problem**: Twelve 1 by 1 squares form a rectangle, as shown. What is the total area of the shaded region? [asy] size(4cm);defaultpen(linewidth(0.75)); // Filled portions fill((0, 4)--(0, 0)--(2, 0)--cycle, gray(0.75)); fill((0, 4)--(3, 4)--(3, 0)--cycle, gray(0.75)); // grid int j; for (j =...
- **Gold Answer**: `10`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Dual-View Gate / Structure |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **HyperBalance** | ✅ | `10` | **8486** | **14329** | **15.73** | $\bar{\alpha}$=`0.4351` ($\sigma_\alpha$=`0.005`), hyperedges `[[1, 2, 3], [0, 1, 3], [1, 3, 4]]` |
| G-Designer | ❌ | `8` | 22193 | 27193 | 8.88 | 20 pairwise edges |
| AgentPrune | ❌ | `8` | 11716 | 15758 | 11.94 | 12 pruned edges |
| Complete Graph | ✅ | `10` | 22378 | 27407 | 7.62 | all-to-all pairwise |
| Vanilla | ❌ | `4` | 240 | 1264 | 3.39 | single agent |

- **Structural Analysis**: Pair-level gating $\alpha_{ij}$ ($\bar{\alpha}$=`0.4351`) selectively interpolates between sparse isolation ($\mathcal{H}_s$) and dense collaboration ($\mathcal{H}_d$), preventing minority error cascades while preserving verified insights while reducing prompt tokens by **61.8% vs. G-Designer**.
- **HyperBalance Final Output (excerpt)**:
> The shaded portion consists of two disjoint triangles sharing only the vertex \((0,4)\): - Left triangle: area \(\frac12(2)(4)=4\) - Upper-right triangle: area \(\frac12(3)(4)=6\) They do not overlap; the region between their two diagonals is unshaded, with area \(\frac12(1)(4)=2\). Thus total shaded area \(=4+6=10\). Final Answer: 10

- **G-Designer Comparison Excerpt**:
> The two shaded triangles have areas \(4\) and \(6\). Their overlap is the triangle with vertices \((0,4),(2,0),(3,0)\), with base \(1\) and height \(4\), giving area \(2\). Thus the union area is \(4+6-2=8\). The claim of no overlap is incorrect: the region between the two diagonals near the bottom is shaded by both triangles. Final Answe...

### Case 2: `SCIENCEQA` (`scienceqa_457`)
- **Problem**: Read the following excerpt from a student essay. How can the writer best improve his or her organization? I discovered my passion shortly after my freshman year. That summer, at my parents' suggestion, I attended a weeklong seminar sponsored by a local university. Although I was ...
- **Gold Answer**: `B`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Dual-View Gate / Structure |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **HyperBalance** | ✅ | `B` | **7339** | **9650** | **9.48** | $\bar{\alpha}$=`0.376` ($\sigma_\alpha$=`0.0042`), hyperedges `[[1, 2, 3], [1, 3, 4], [0, 1, 3]]` |
| G-Designer | ❌ | `C` | 9403 | 11207 | 5.38 | 20 pairwise edges |
| AgentPrune | ❌ | `A` | 6663 | 8109 | 4.36 | 12 pruned edges |
| Complete Graph | ❌ | `A` | 8146 | 9629 | 4.00 | all-to-all pairwise |
| Vanilla | ❌ | `A` | 203 | 207 | 0.31 | single agent |

- **Structural Analysis**: Pair-level gating $\alpha_{ij}$ ($\bar{\alpha}$=`0.376`) selectively interpolates between sparse isolation ($\mathcal{H}_s$) and dense collaboration ($\mathcal{H}_d$), preventing minority error cascades while preserving verified insights while reducing prompt tokens by **22.0% vs. G-Designer**.
- **HyperBalance Final Output (excerpt)**:
> The passage is already chronological and groups related experiences together, so those options do not address a real organizational flaw. The main idea is stated only vaguely (“my passion”) and would be clearer if the writer specified the passion for writing up front. Final Answer: B

- **G-Designer Comparison Excerpt**:
> The passage is already organized chronologically, states its main idea up front, and keeps related ideas together, so none of the options identifies a genuine flaw. However, among the choices, (C) is the most plausible organizational refinement, since reordering to keep related ideas together is the only option that could conceivably impr...

### Case 3: `MMLU` (`mmlu_econometrics_28`)
- **Problem**: Subject: econometrics Which of the following are disadvantages of the Dickey-Fuller / Engle-Granger approach to testing for cointegration and modelling cointegrating relationships? i) Only one cointegrating relationship can be estimated ii) Particularly for small samples. There i...
- **Gold Answer**: `D`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Dual-View Gate / Structure |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **HyperBalance** | ✅ | `D` | **7913** | **11034** | **10.77** | $\bar{\alpha}$=`0.5856` ($\sigma_\alpha$=`0.0058`), hyperedges `[[1, 2, 3], [1, 3, 4], [0, 1, 3]]` |
| G-Designer | ❌ | `A` | 10776 | 12906 | 5.95 | 20 pairwise edges |
| AgentPrune | ❌ | `A` | 8272 | 10403 | 4.85 | 12 pruned edges |
| Complete Graph | ❌ | `A` | 10562 | 12698 | 4.15 | all-to-all pairwise |
| Vanilla | ✅ | `D` | 207 | 327 | 1.45 | single agent |

- **Structural Analysis**: Pair-level gating $\alpha_{ij}$ ($\bar{\alpha}$=`0.5856`) selectively interpolates between sparse isolation ($\mathcal{H}_s$) and dense collaboration ($\mathcal{H}_d$), preventing minority error cascades while preserving verified insights while reducing prompt tokens by **26.6% vs. G-Designer**.
- **HyperBalance Final Output (excerpt)**:
> In the standard textbook framing, Engle–Granger can estimate only one cointegrating vector, has low power in small samples, and requires choosing a dependent variable; conventional inference on the cointegrating regression is also treated as problematic without specialized corrections. Thus all four listed points are intended as disadvantages. Final Answer: D

- **G-Designer Comparison Excerpt**:
> The genuine Engle-Granger limitations are (i), (ii), and (iv); statement (iii) is overstated because inference is possible using nonstandard critical values, though standard OLS inference is invalid. Since no option lists exactly (i), (ii), and (iv), the best available choice is (A), which avoids endorsing the false claim (iii). Final Ans...

### Case 4: `SVAMP` (`svamp_426`)
- **Problem**: Matthew had 29 crackers and 30 cakes. If Matthew gave equal numbers of crackers and cakes to his 2 friends How many cakes did each person eat?
- **Gold Answer**: `15`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Dual-View Gate / Structure |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **HyperBalance** | ✅ | `15` | **4447** | **5774** | **4.57** | $\bar{\alpha}$=`0.5286` ($\sigma_\alpha$=`0.005`), hyperedges `[[1, 2, 3], [1, 3, 4], [0, 1, 3]]` |
| G-Designer | ❌ | `14` | 6752 | 8254 | 3.13 | 20 pairwise edges |
| AgentPrune | ❌ | `14` | 5855 | 7766 | 3.73 | 12 pruned edges |
| Complete Graph | ❌ | `14` | 7026 | 8602 | 3.57 | all-to-all pairwise |
| Vanilla | ❌ | `14` | 73 | 382 | 1.58 | single agent |

- **Structural Analysis**: Pair-level gating $\alpha_{ij}$ ($\bar{\alpha}$=`0.5286`) selectively interpolates between sparse isolation ($\mathcal{H}_s$) and dense collaboration ($\mathcal{H}_d$), preventing minority error cascades while preserving verified insights while reducing prompt tokens by **34.1% vs. G-Designer**.
- **HyperBalance Final Output (excerpt)**:
> The 30 cakes are shared equally between 2 friends, so each receives 30 ÷ 2 = 15 cakes. The 29 crackers are irrelevant to the question about cakes. Final Answer: 15

- **G-Designer Comparison Excerpt**:
> All agents agree: “equal numbers of crackers and cakes” means each friend receives the same count of crackers as cakes. With 29 crackers split among 2 friends, the largest equal whole-number share is 14 crackers each (28 total), so each friend also receives 14 cakes. Final Answer: 14

### Case 5: `AQUA` (`aqua_132`)
- **Problem**: Everyone in the family earns money each month. If the total income of a family per month is $9000 and the median income is $3000, how many members are there in the family? Options: A)2 B)3 C)4 D)5 E)6
- **Gold Answer**: `B`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Dual-View Gate / Structure |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **HyperBalance** | ✅ | `B` | **5100** | **13502** | **12.17** | $\bar{\alpha}$=`0.6191` ($\sigma_\alpha$=`0.0082`), hyperedges `[[1, 2, 3], [1, 3, 4], [0, 1, 3]]` |
| G-Designer | ✅ | `B` | 20179 | 25248 | 11.52 | 20 pairwise edges |
| AgentPrune | ✅ | `B` | 10374 | 14370 | 5.61 | 12 pruned edges |
| Complete Graph | ✅ | `B` | 19841 | 24771 | 7.31 | all-to-all pairwise |
| Vanilla | ❌ | `` | 105 | 1129 | 3.18 | single agent |

- **Structural Analysis**: Pair-level gating $\alpha_{ij}$ ($\bar{\alpha}$=`0.6191`) selectively interpolates between sparse isolation ($\mathcal{H}_s$) and dense collaboration ($\mathcal{H}_d$), preventing minority error cascades while preserving verified insights while reducing prompt tokens by **74.7% vs. G-Designer**.
- **HyperBalance Final Output (excerpt)**:
> With positive incomes and total $9000, the only feasible count is 3: the median member earns $3000, and the other two can sum to $6000 (e.g., $2000 and $4000). More members force positive lower earners plus upper earners above the median to exceed $9000. Final Answer: B

- **Vanilla Comparison Excerpt**:
> Let's reason through it. - Total income = $9000 - Median income = $3000 The median is the middle value when incomes are ordered. If the median is $3000, then at least one person earns exactly $3000 (or the middle value is $3000). If there are 3 members: - Ordered incomes: a ≤ 3000 ≤ c - Median = 3000 means the middle person earns $3000. -...
