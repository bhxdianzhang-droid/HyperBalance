from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperbalance.config import ExperimentConfig
from hyperbalance.core.encoder import NodeEncoder
from hyperbalance.core.hypergraph import (
    HypergraphTopology,
    TwoLayerHGCN,
    affinity_to_hyperedges,
    build_chain_hypergraph,
    build_dense_hypergraph,
    singular_value_thresholding,
)
from hyperbalance.core.llm import AsyncLLMClient, TokenStats
from hyperbalance.methods.base import (
    BaseMultiAgentMethod,
    EpisodeResult,
    consensus_margin,
    distill_hyperedge_message,
    extract_candidate_signal,
    select_distinct_representatives,
)


class HyperBalanceDualViewNet(nn.Module):

    def __init__(
        self,
        in_dim: int = 384,
        hidden_dim: int = 64,
        gate_hidden: int = 128,
        sparsity_zeta: float = 0.1,
        kl_weight: float = 0.1,
        use_hyper_attention: bool = True,
        ablation: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.sparsity_zeta = 0.0 if ablation == "wo_nuclear" else sparsity_zeta
        self.kl_weight = 0.0 if ablation == "wo_vae" else kl_weight
        self.ablation = ablation


        self.sparse_mu = TwoLayerHGCN(in_dim, hidden_dim, hidden_dim, use_attention=use_hyper_attention)
        self.sparse_logvar = TwoLayerHGCN(in_dim, hidden_dim, hidden_dim, use_attention=use_hyper_attention)


        self.dense_mu = TwoLayerHGCN(in_dim, hidden_dim, hidden_dim, use_attention=use_hyper_attention)
        self.dense_logvar = TwoLayerHGCN(in_dim, hidden_dim, hidden_dim, use_attention=use_hyper_attention)


        self.task_proj = nn.Linear(in_dim, hidden_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 5, gate_hidden),
            nn.LayerNorm(gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )

        self.global_gate_logit = nn.Parameter(torch.tensor(0.0))

    def _encode_view(
        self,
        mu_net: nn.Module,
        lv_net: nn.Module,
        X_tilde: torch.Tensor,
        H_v: torch.Tensor,
        training: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = mu_net(X_tilde, H_v)
        log_sigma = torch.clamp(lv_net(X_tilde, H_v), -4.0, 2.0)
        sigma = torch.exp(log_sigma)
        if self.ablation == "wo_vae" or not training:
            Z = mu
        else:
            Z = mu + sigma * torch.randn_like(sigma)
        kl = -0.5 * torch.mean(1.0 + 2.0 * log_sigma - mu.pow(2) - sigma.pow(2))
        return Z, kl

    def forward(
        self,
        X_agent_q: torch.Tensor,
        x_task: torch.Tensor,
        top_k: int = 2,
        training: bool = False,
    ) -> Tuple[HypergraphTopology, torch.Tensor, torch.Tensor, torch.Tensor]:
        N = X_agent_q.shape[0]
        device = X_agent_q.device

        X_tilde = torch.cat([X_agent_q, x_task.unsqueeze(0)], dim=0)
        H_s = build_chain_hypergraph(N, include_task_node=True).to(device)
        H_d = build_dense_hypergraph(N, include_task_node=True).to(device)


        Z_s_full, kl_s = self._encode_view(self.sparse_mu, self.sparse_logvar, X_tilde, H_s, training)
        Z_d_full, kl_d = self._encode_view(self.dense_mu, self.dense_logvar, X_tilde, H_d, training)
        Z_s = Z_s_full[:N]
        Z_d = Z_d_full[:N]


        scale = float(self.hidden_dim) ** -0.5
        M_s = torch.sigmoid((Z_s @ Z_s.t()) * scale)
        M_d = torch.sigmoid((Z_d @ Z_d.t()) * scale)


        if self.ablation == "wo_dense_view":
            alpha = torch.zeros((N, N), device=device, dtype=M_s.dtype)
            S = M_s
            total_kl = kl_s
        elif self.ablation == "wo_sparse_view":
            alpha = torch.ones((N, N), device=device, dtype=M_d.dtype)
            S = M_d
            total_kl = kl_d
        elif self.ablation == "wo_gating":
            alpha = torch.sigmoid(self.global_gate_logit).expand(N, N)
            S = alpha * M_d + (1.0 - alpha) * M_s
            total_kl = kl_s + kl_d
        else:
            t_proj = F.gelu(self.task_proj(x_task)).view(1, 1, -1).expand(N, N, -1)
            zs_i = Z_s.unsqueeze(1).expand(N, N, -1)
            zd_i = Z_d.unsqueeze(1).expand(N, N, -1)
            zs_j = Z_s.unsqueeze(0).expand(N, N, -1)
            zd_j = Z_d.unsqueeze(0).expand(N, N, -1)
            gate_in = torch.cat([zs_i, zd_i, zs_j, zd_j, t_proj], dim=-1)
            alpha = torch.sigmoid(self.gate_mlp(gate_in).squeeze(-1))
            S = alpha * M_d + (1.0 - alpha) * M_s
            total_kl = kl_s + kl_d


        S_tilde, nuclear_norm = singular_value_thresholding(S, self.sparsity_zeta)
        S_tilde = torch.clamp(S_tilde, 0.0, 1.0)


        topo, log_prob = affinity_to_hyperedges(S_tilde, top_k=top_k, sample=training)
        topo.metadata.update(
            {
                "mean_alpha": float(alpha.detach().mean().item()),
                "std_alpha": float(alpha.detach().std().item()),
                "nuclear_norm": float(nuclear_norm.detach().item()),
                "kl_loss": float(total_kl.detach().item()),
            }
        )
        aux_loss = self.kl_weight * total_kl
        return topo, log_prob, aux_loss, alpha.detach()


class HyperBalanceMethod(BaseMultiAgentMethod):

    name = "hyperbalance"

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder) -> None:
        super().__init__(config, llm, encoder)
        ablation = config.topology.ablation
        use_attn = config.topology.use_hyper_attention and (ablation != "wo_distillation")
        self.net = HyperBalanceDualViewNet(
            in_dim=encoder.dim,
            hidden_dim=config.topology.hidden_dim,
            gate_hidden=config.topology.decoder_hidden_dim,
            sparsity_zeta=config.topology.sparsity_zeta,
            kl_weight=config.topology.kl_weight,
            use_hyper_attention=use_attn,
            ablation=ablation,
        ).to(self.device)

    def trainable_module(self) -> Optional[nn.Module]:
        return self.net

    def _compute_reliability_weights(
        self,
        members: List[int],
        outputs: Dict[int, str],
        alpha_matrix: torch.Tensor,
    ) -> List[float]:
        signals = [extract_candidate_signal(outputs.get(m, ""), self.dataset) for m in members]
        counts = Counter(s for s in signals if s != "UNDECIDED")
        total_valid = max(1, sum(counts.values()))

        weights: List[float] = []
        for idx_pos, m in enumerate(members):
            sig = signals[idx_pos]

            other = [j for j in members if j != m]
            gate_w = float(alpha_matrix[m, other].mean().item()) if other else 0.5

            support = counts.get(sig, 0) / total_valid if sig != "UNDECIDED" else 0.25

            ver_bonus = 0.35 if ("python-verified" in sig or "PASSED" in sig) else 0.0
            reliability = min(1.0, max(0.1, 0.4 * gate_w + 0.45 * support + ver_bonus))
            weights.append(reliability)
        return weights

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t_start = time.perf_counter()
        ep_stats = TokenStats()
        ablation = self.config.topology.ablation
        compact_mode = self.config.topology.use_compact_distillation and (ablation != "wo_distillation")
        conf_gating = self.config.topology.use_confidence_gating and (ablation != "wo_distillation")
        interventions = interventions or {}


        t_topo0 = time.perf_counter()
        q_short = question[:400]
        agent_q_texts = [f"{p.profile_text(self.config.llm.model)} Task: {q_short}" for p in self.profiles]
        X_agent_q = self.encoder.encode(agent_q_texts).to(self.device)
        x_task = self.encoder.encode_one(question).to(self.device)

        if training:
            topo, log_prob, aux_loss, alpha_mat = self.net(
                X_agent_q, x_task, top_k=self.config.topology.top_k, training=True
            )
        else:
            with torch.no_grad():
                topo, log_prob, aux_loss, alpha_mat = self.net(
                    X_agent_q, x_task, top_k=self.config.topology.top_k, training=False
                )
        topo_overhead = time.perf_counter() - t_topo0

        num_rounds = self.config.topology.num_rounds
        hyperedge_states: Dict[int, str] = {}
        latest_outputs: Dict[int, str] = {}
        round_traces: List[Dict[str, object]] = []

        for r in range(num_rounds):
            tasks = []
            for idx, agent in enumerate(self.agents):
                e_ids = topo.agent_hyperedges(idx)
                if r == 0:
                    ctx = ""
                else:
                    blocks = []
                    for eid in e_ids:
                        if eid in hyperedge_states:

                            members = topo.hyperedges[eid]
                            other = [m for m in members if m != idx]
                            mean_a = float(alpha_mat[idx, other].mean().item()) if other else 0.5
                            regime = "high-trust insight sharing" if mean_a >= 0.5 else "cautious cross-verification"
                            blocks.append(
                                f"[Hyperedge e{eid} | Mode: {regime} (alpha={mean_a:.2f})]\n{hyperedge_states[eid]}"
                            )
                    ctx = "\n\n".join(blocks)
                tasks.append(
                    agent.act(
                        question,
                        peer_context=ctx,
                        entry_point=entry_point,
                        forced_output=interventions.get(idx),
                    )
                )

            results = await asyncio.gather(*tasks)
            round_rec: Dict[str, object] = {"round": r + 1, "agents": {}, "hyperedges": {}}
            for idx, (out, resp) in enumerate(results):
                latest_outputs[idx] = out
                ep_stats.add(resp.stats)
                round_rec["agents"][self.profiles[idx].role] = out


            for eid, members in enumerate(topo.hyperedges):
                weights = (
                    self._compute_reliability_weights(members, latest_outputs, alpha_mat)
                    if conf_gating
                    else [1.0] * len(members)
                )

                pairs_and_w = [
                    ((self.profiles[m].role, latest_outputs[m]), w)
                    for m, w in zip(members, weights)
                    if m in latest_outputs
                ]
                if conf_gating and len(pairs_and_w) >= 3:
                    max_w = max(w for _, w in pairs_and_w)
                    filtered = [(pair, w) for pair, w in pairs_and_w if w >= max_w - 0.35]
                    if filtered:
                        pairs_and_w = filtered

                state_str = distill_hyperedge_message(
                    [p for p, _ in pairs_and_w],
                    dataset=self.dataset,
                    max_tokens=130,
                    member_weights=[w for _, w in pairs_and_w],
                    compact_mode=compact_mode,
                )
                hyperedge_states[eid] = state_str
                round_rec["hyperedges"][f"e{eid}"] = {
                    "members": [self.profiles[m].role for m in members],
                    "weights": [round(w, 3) for w in weights],
                    "summary": state_str,
                }
            round_traces.append(round_rec)

            unanimous, _, verified_unanimous = consensus_margin(latest_outputs, self.dataset)
            if compact_mode and not training and ((r == 0 and verified_unanimous) or (r >= 1 and unanimous)):
                break

        unanimous, supermaj, _ = consensus_margin(latest_outputs, self.dataset)

        all_members = list(range(len(self.agents)))
        global_w = (
            self._compute_reliability_weights(all_members, latest_outputs, alpha_mat)
            if conf_gating
            else [1.0] * len(self.agents)
        )
        reliability_tally = "; ".join(
            f"{self.profiles[i].role} (rel={global_w[i]:.2f}): {extract_candidate_signal(latest_outputs[i], self.dataset)}"
            for i in all_members
            if i in latest_outputs
        )
        unified_mem = (
            f"[Reliability-Weighted Consensus Tally] {reliability_tally}\n\n"
            + "\n\n".join(f"[Balanced Hyperedge e{eid}]: {txt}" for eid, txt in hyperedge_states.items())
        )
        roles = [p.role for p in self.profiles]
        rep_inputs = select_distinct_representatives(latest_outputs, roles, self.dataset, weights=global_w)
        need_deep = (
            compact_mode
            and not training
            and not unanimous
            and ablation != "wo_dense_view"
        )
        final_resp = await self.summarizer.aggregate(
            question,
            agent_outputs=rep_inputs,
            extra_memory=unified_mem,
            deep_verify=need_deep,
        )
        ep_stats.add(final_resp.stats)

        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final_resp.content,
            stats=ep_stats,
            wall_clock_s=time.perf_counter() - t_start,
            topology_overhead_s=topo_overhead,
            topology_summary=topo.to_summary_dict(),
            round_traces=round_traces,
            log_prob=log_prob if training else None,
            aux_loss=aux_loss if training else None,
        )
