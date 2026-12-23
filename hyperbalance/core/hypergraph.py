from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_chain_hypergraph(num_agents: int, include_task_node: bool = True) -> torch.Tensor:
    num_base_edges = max(1, num_agents - 1)
    if num_agents == 1:
        H_agents = torch.ones((1, 1), dtype=torch.float32)
    else:
        H_agents = torch.zeros((num_agents, num_base_edges), dtype=torch.float32)
        for i in range(num_base_edges):
            H_agents[i, i] = 1.0
            H_agents[i + 1, i] = 1.0

    if not include_task_node:
        return H_agents

    total_nodes = num_agents + 1
    total_edges = num_base_edges + num_agents
    H = torch.zeros((total_nodes, total_edges), dtype=torch.float32)
    H[:num_agents, :num_base_edges] = H_agents
    for i in range(num_agents):
        H[i, num_base_edges + i] = 1.0
        H[num_agents, num_base_edges + i] = 1.0
    return H


def build_dense_hypergraph(num_agents: int, include_task_node: bool = True) -> torch.Tensor:
    if not include_task_node:
        return torch.ones((num_agents, 1), dtype=torch.float32)

    total_nodes = num_agents + 1
    total_edges = 1 + num_agents
    H = torch.zeros((total_nodes, total_edges), dtype=torch.float32)
    H[:, 0] = 1.0
    for i in range(num_agents):
        H[i, 1 + i] = 1.0
        H[num_agents, 1 + i] = 1.0
    return H


def hypergraph_to_pairwise_adj(H: torch.Tensor) -> torch.Tensor:
    adj = (H @ H.t() > 0).float()
    adj.fill_diagonal_(0.0)
    return adj


def normalize_hypergraph_propagation(
    H: torch.Tensor,
    W: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    num_nodes, num_edges = H.shape
    if num_edges == 0:
        return torch.eye(num_nodes, device=H.device, dtype=H.dtype)

    if W is None:
        w_vec = torch.ones(num_edges, device=H.device, dtype=H.dtype)
    elif W.ndim == 2:
        w_vec = torch.diagonal(W)
    else:
        w_vec = W


    b_deg = H.sum(dim=0).clamp(min=eps)
    b_inv = 1.0 / b_deg


    d_deg = (H * w_vec.unsqueeze(0)).sum(dim=1).clamp(min=eps)
    d_inv_sqrt = torch.rsqrt(d_deg)


    scaled_H = H * (w_vec * b_inv).unsqueeze(0)
    P = scaled_H @ H.t()
    P = d_inv_sqrt.unsqueeze(1) * P * d_inv_sqrt.unsqueeze(0)
    return P


class HypergraphConv(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(
        self,
        X: torch.Tensor,
        H: torch.Tensor,
        W: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        P = normalize_hypergraph_propagation(H, W)
        return P @ self.linear(X)


class HyperAttentionConv(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)
        self.attn = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.Tanh(),
            nn.Linear(out_dim, 1),
        )

    def forward(
        self,
        X: torch.Tensor,
        H: torch.Tensor,
        task_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        Z = self.linear(X)
        num_edges = H.shape[1]
        if num_edges == 0:
            return Z

        edge_deg = H.sum(dim=0).clamp(min=1e-8).unsqueeze(1)
        edge_feat = (H.t() @ Z) / edge_deg
        if task_context is None:
            ctx = Z[-1:].expand(num_edges, -1)
        else:
            ctx = task_context.view(1, -1).expand(num_edges, -1)
            if ctx.shape[1] != Z.shape[1]:
                ctx = Z[-1:].expand(num_edges, -1)

        scores = self.attn(torch.cat([edge_feat, ctx], dim=-1)).squeeze(-1)
        w_vec = F.softmax(scores, dim=0) * float(num_edges)
        P = normalize_hypergraph_propagation(H, w_vec)
        return P @ Z


class TwoLayerHGCN(nn.Module):

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        use_attention: bool = False,
    ) -> None:
        super().__init__()
        conv_cls = HyperAttentionConv if use_attention else HypergraphConv
        self.conv1 = conv_cls(in_dim, hidden_dim)
        self.conv2 = conv_cls(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm(self.conv1(X, H)))
        h = self.dropout(h)
        return self.conv2(h, H)


class PairwiseGCNConv(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, X: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        N = adj.shape[0]
        a_hat = adj + torch.eye(N, device=adj.device, dtype=adj.dtype)
        deg = a_hat.sum(dim=1).clamp(min=1e-8)
        d_inv_sqrt = torch.rsqrt(deg)
        norm_adj = d_inv_sqrt.unsqueeze(1) * a_hat * d_inv_sqrt.unsqueeze(0)
        return norm_adj @ self.linear(X)


def singular_value_thresholding(S: torch.Tensor, zeta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    if zeta <= 0.0:
        sv = torch.linalg.svdvals(S)
        return S, sv.sum()

    U, sigma, Vh = torch.linalg.svd(S, full_matrices=False)
    sigma_shrunk = F.relu(sigma - zeta)
    S_tilde = (U * sigma_shrunk.unsqueeze(0)) @ Vh
    return S_tilde, sigma_shrunk.sum()


class LowRankNuclearRefiner(nn.Module):

    def __init__(self, rank: int = 16, zeta: float = 0.1) -> None:
        super().__init__()
        self.rank = rank
        self.zeta = zeta

    def forward(
        self,
        S: torch.Tensor,
        A_anchor: Optional[torch.Tensor] = None,
        zeta: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.zeta if zeta is None else zeta
        N = S.shape[0]
        r = min(self.rank, N)


        U_s, _, _ = torch.linalg.svd(S.detach(), full_matrices=False)
        Z = U_s[:, :r]

        if A_anchor is not None:
            target = 0.5 * (S + A_anchor.to(S.device, S.dtype))
            eff_zeta = 0.5 * z
        else:
            target = S
            eff_zeta = z

        M = Z.t() @ target @ Z
        W_star, nuclear_norm = singular_value_thresholding(M, eff_zeta)
        S_tilde = Z @ W_star @ Z.t()
        S_tilde = torch.clamp(S_tilde, 0.0, 1.0)

        if A_anchor is not None:
            anchor_loss = F.mse_loss(S_tilde, A_anchor.to(S.device, S.dtype), reduction="sum")
        else:
            anchor_loss = torch.tensor(0.0, device=S.device, dtype=S.dtype)

        return S_tilde, nuclear_norm, anchor_loss


@dataclass
class HypergraphTopology:

    num_agents: int
    hyperedges: List[List[int]]
    affinity_matrix: Optional[torch.Tensor] = None
    hyperedge_weights: List[float] = field(default_factory=list)
    metadata: Dict[str, float] = field(default_factory=dict)

    @property
    def num_hyperedges(self) -> int:
        return len(self.hyperedges)

    @property
    def avg_hyperedge_size(self) -> float:
        if not self.hyperedges:
            return 0.0
        return float(sum(len(e) for e in self.hyperedges) / len(self.hyperedges))

    @property
    def incidence_matrix(self) -> torch.Tensor:
        H = torch.zeros((self.num_agents, max(1, len(self.hyperedges))), dtype=torch.float32)
        for e_idx, members in enumerate(self.hyperedges):
            for v in members:
                if 0 <= v < self.num_agents:
                    H[v, e_idx] = 1.0
        return H

    @property
    def sparsity_ratio(self) -> float:
        if self.num_agents <= 1:
            return 1.0
        max_pairs = self.num_agents * (self.num_agents - 1)
        active_pairs: Set[Tuple[int, int]] = set()
        for e in self.hyperedges:
            for u in e:
                for v in e:
                    if u != v:
                        active_pairs.add((u, v))
        return max(0.0, 1.0 - len(active_pairs) / max_pairs)

    def agent_hyperedges(self, agent_idx: int) -> List[int]:
        return [e_idx for e_idx, members in enumerate(self.hyperedges) if agent_idx in members]

    def in_neighbors(self, agent_idx: int) -> List[int]:
        neighbors: Set[int] = set()
        for members in self.hyperedges:
            if agent_idx in members:
                for m in members:
                    if m != agent_idx:
                        neighbors.add(m)
        return sorted(neighbors)

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "num_agents": self.num_agents,
            "num_hyperedges": self.num_hyperedges,
            "hyperedges": self.hyperedges,
            "avg_hyperedge_size": round(self.avg_hyperedge_size, 3),
            "sparsity_ratio": round(self.sparsity_ratio, 4),
            "metadata": {k: round(float(v), 4) for k, v in self.metadata.items()},
        }


def affinity_to_hyperedges(
    S_tilde: torch.Tensor,
    top_k: int = 2,
    min_affinity: float = 0.08,
    sample: bool = False,
    temperature: float = 1.0,
    max_hyperedges: Optional[int] = None,
    jaccard_prune_threshold: float = 0.65,
) -> Tuple[HypergraphTopology, torch.Tensor]:
    N = S_tilde.shape[0]
    k_eff = min(max(1, top_k), max(1, N - 1))
    cap_edges = max_hyperedges if max_hyperedges is not None else max(2, N // 2)

    eye = torch.eye(N, device=S_tilde.device, dtype=S_tilde.dtype)
    probs = torch.clamp(S_tilde * (1.0 - eye), 1e-5, 1.0 - 1e-5)

    candidates: List[Tuple[float, Tuple[int, ...]]] = []
    seen_sets: Set[Tuple[int, ...]] = set()
    log_prob_terms: List[torch.Tensor] = []

    for i in range(N):
        row = probs[i]
        mask_other = torch.ones(N, device=S_tilde.device, dtype=torch.bool)
        mask_other[i] = False
        other_indices = torch.nonzero(mask_other, as_tuple=False).squeeze(-1)
        other_scores = row[other_indices]

        if sample:
            logits = torch.log(other_scores.clamp(min=1e-5)) / max(temperature, 1e-3)
            dist_probs = F.softmax(logits, dim=-1)
            chosen_local = torch.multinomial(dist_probs, num_samples=k_eff, replacement=False)
            chosen_partners = other_indices[chosen_local]
            log_prob_terms.append(torch.log(dist_probs[chosen_local].clamp(min=1e-6)).sum())
        else:
            top_vals, top_local = torch.topk(other_scores, k=k_eff)
            keep_mask = top_vals >= min_affinity
            if not bool(keep_mask.any()):
                keep_mask[0] = True
            chosen_local = top_local[keep_mask]
            chosen_partners = other_indices[chosen_local]
            sel_mask = torch.zeros(N, device=S_tilde.device, dtype=torch.bool)
            sel_mask[chosen_partners] = True
            sel_mask[i] = False
            lp_pos = torch.log(row[sel_mask].clamp(min=1e-5)).sum()
            unsel_mask = (~sel_mask) & mask_other
            lp_neg = torch.log((1.0 - row[unsel_mask]).clamp(min=1e-5)).sum()
            log_prob_terms.append(lp_pos + 0.25 * lp_neg)

        members = tuple(sorted({i, *[int(x.item()) for x in chosen_partners]}))
        if members not in seen_sets:
            seen_sets.add(members)
            edge_weight = float(S_tilde[i, chosen_partners].mean().item())
            candidates.append((edge_weight, members))


    candidates.sort(key=lambda x: x[0], reverse=True)
    hyperedges: List[List[int]] = []
    weights: List[float] = []
    covered: Set[int] = set()

    for w_val, mem_tuple in candidates:
        mset = set(mem_tuple)
        adds_new_agent = bool(mset - covered)
        max_jacc = max(
            (len(mset & set(existing)) / max(1, len(mset | set(existing))) for existing in hyperedges),
            default=0.0,
        )
        if adds_new_agent or (len(hyperedges) < cap_edges and max_jacc < jaccard_prune_threshold):
            hyperedges.append(list(mem_tuple))
            weights.append(w_val)
            covered.update(mset)
        if len(covered) == N and len(hyperedges) >= cap_edges:
            break


    if len(covered) < N and hyperedges:
        for missing in range(N):
            if missing not in covered:
                best_e = max(
                    range(len(hyperedges)),
                    key=lambda ei: float(S_tilde[missing, hyperedges[ei]].mean().item()),
                )
                hyperedges[best_e] = sorted(set(hyperedges[best_e]) | {missing})

    log_prob = torch.stack(log_prob_terms).sum() if log_prob_terms else torch.tensor(0.0, device=S_tilde.device)
    topo = HypergraphTopology(
        num_agents=N,
        hyperedges=hyperedges,
        affinity_matrix=S_tilde.detach().cpu(),
        hyperedge_weights=weights,
    )
    return topo, log_prob
