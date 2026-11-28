import torch
import torch.nn as nn
import torch.nn.functional as F
from src.integrity import ComputationalIntegrityChecker


def safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    norm = torch.linalg.vector_norm(x, ord=2, dim=dim, keepdim=True)
    if (norm == 0).any():
        return x
    return x / torch.clamp(norm, min=eps)


class SharedProjectionHead(nn.Module):
    """Maps 768-d HT-SAT and BERT local sequences into a 512-d shared semantic space."""
    def __init__(self, audio_in_dim: int = 768, text_in_dim: int = 768, shared_dim: int = 512):
        super().__init__()
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_in_dim, shared_dim),
            nn.ReLU(inplace=True),
            nn.Linear(shared_dim, shared_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_in_dim, shared_dim),
            nn.ReLU(inplace=True),
            nn.Linear(shared_dim, shared_dim),
        )

    def forward(self, audio_feats: torch.Tensor, text_feats: torch.Tensor):
        f_a = safe_l2_normalize(self.audio_proj(audio_feats), dim=-1)
        f_t = safe_l2_normalize(self.text_proj(text_feats), dim=-1)
        return f_a, f_t


class DirectionalLGMMStream(nn.Module):
    """
    Computes unidirectional Local-to-Global Multiscale Matching (Query -> Context)
    for all pairs (M queries x N contexts) in a batch without materializing [M, N, L_q, D].
    """

    def __init__(
        self,
        tau_w: float = 0.25,
        lse_lambda: float = 10.0,
        checker: ComputationalIntegrityChecker = None,
    ):
        super().__init__()
        self.tau_w = tau_w
        self.lse_lambda = lse_lambda
        self.checker = checker or ComputationalIntegrityChecker()

    def forward(self, query_seq: torch.Tensor, context_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query_seq:   [M, L_q, D] L2-normalized local query embeddings
            context_seq: [N, L_c, D] L2-normalized local context embeddings
        Returns:
            S_g:         [M, N] global directional similarity matrix
        """
        self.checker.check_l2_normalized(query_seq, "query_seq")
        self.checker.check_l2_normalized(context_seq, "context_seq")

        # Local-Local Interaction: s_{ij} = f_{q,i}^T f_{c,j} -> [M, N, L_q, L_c]
        sim_matrix = torch.einsum("mld,nkd->mnlk", query_seq, context_seq)
        self.checker.check_cosine_bounds(sim_matrix, "local_local_sim")

        # Normalize s_{ij} across the query length dimension (L_q)
        s_bar = sim_matrix / torch.sqrt(torch.sum(sim_matrix ** 2, dim=2, keepdim=True) + 1e-8)

        # Softmax along context length dimension (L_c)
        weights = F.softmax(s_bar / self.tau_w, dim=-1)
        self.checker.check_attention_distribution(weights, "local_attention_weights", dim=-1)

        # Local-Global Interaction via dot-product identity (avoids [M, N, L_q, D] memory spike):
        # f_{q,i}^T v_{q,i}^c = sum_j w_{ij} (f_{q,i}^T f_{c,j}) -> [M, N, L_q]
        dot_unnorm = torch.sum(weights * sim_matrix, dim=-1)

        # ||v_{q,i}^c||_2 = sqrt(sum_{j,k} w_{ij} w_{ik} (f_{c,j}^T f_{c,k})) -> [M, N, L_q]
        context_gram = torch.bmm(context_seq, context_seq.transpose(1, 2))
        v_norm_sq = torch.einsum("mnli,nij,mnlj->mnl", weights, context_gram, weights)
        v_norm = torch.sqrt(torch.clamp(v_norm_sq, min=0.0))

        local_global_sim = torch.where(
            v_norm == 0,
            torch.zeros_like(dot_unnorm),
            dot_unnorm / torch.clamp(v_norm, min=1e-12),
        )
        self.checker.check_cosine_bounds(local_global_sim, "local_global_sim")

        # Global-Global Interaction via LogSumExp (LSE) pooling
        S_g = torch.logsumexp(self.lse_lambda * local_global_sim, dim=-1) / self.lse_lambda
        self.checker.check_finite(S_g, "global_directional_S_g")
        return S_g


class BidirectionalLGMM(nn.Module):
    """
    Proposed Symmetric Bidirectional LGMM:
    Computes parallel A->T and T->A multiscale streams and fuses them via
    S_g(A, T) = 0.5 * [S_g(A -> T) + S_g(T -> A)].
    Also computes symmetric intra-modal similarities S_g(A, A) and S_g(T, T) for CMSC.
    """

    def __init__(
        self,
        audio_in_dim: int = 768,
        text_in_dim: int = 768,
        shared_dim: int = 512,
        tau_w: float = 0.25,
        lse_lambda: float = 10.0,
        checker: ComputationalIntegrityChecker = None,
    ):
        super().__init__()
        self.checker = checker or ComputationalIntegrityChecker()
        self.proj = SharedProjectionHead(audio_in_dim, text_in_dim, shared_dim)
        self.a2t_stream = DirectionalLGMMStream(tau_w, lse_lambda, self.checker)
        self.t2a_stream = DirectionalLGMMStream(tau_w, lse_lambda, self.checker)

    def compute_cross_modal_sim(self, f_a: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
        s_a2t = self.a2t_stream(f_a, f_t)
        s_t2a = self.t2a_stream(f_t, f_a).transpose(0, 1)
        s_sym = 0.5 * (s_a2t + s_t2a)
        self.checker.check_finite(s_sym, "symmetric_S_g_AT")
        return s_sym

    def compute_intra_modal_sim(self, f_seq: torch.Tensor, stream: DirectionalLGMMStream) -> torch.Tensor:
        s_dir = stream(f_seq, f_seq)
        s_sym = 0.5 * (s_dir + s_dir.transpose(0, 1))
        self.checker.check_finite(s_sym, "symmetric_intra_S_g")
        return s_sym

    def forward(self, audio_feats: torch.Tensor, text_feats: torch.Tensor):
        f_a, f_t = self.proj(audio_feats, text_feats)
        s_at = self.compute_cross_modal_sim(f_a, f_t)
        s_aa = self.compute_intra_modal_sim(f_a, self.a2t_stream)
        s_tt = self.compute_intra_modal_sim(f_t, self.t2a_stream)
        return {"S_AT": s_at, "S_AA": s_aa, "S_TT": s_tt}


class AsymmetricLGMM(nn.Module):
    """Baseline 1: Original unidirectional LGMM"""
    def __init__(
        self,
        audio_in_dim: int = 768,
        text_in_dim: int = 768,
        shared_dim: int = 512,
        tau_w: float = 0.25,
        lse_lambda: float = 10.0,
        checker: ComputationalIntegrityChecker = None,
    ):
        super().__init__()
        self.checker = checker or ComputationalIntegrityChecker()
        self.proj = SharedProjectionHead(audio_in_dim, text_in_dim, shared_dim)
        self.stream = DirectionalLGMMStream(tau_w, lse_lambda, self.checker)

    def forward(self, audio_feats: torch.Tensor, text_feats: torch.Tensor):
        f_a, f_t = self.proj(audio_feats, text_feats)
        s_at = self.stream(f_a, f_t)
        s_aa = self.stream(f_a, f_a)
        s_tt = self.stream(f_t, f_t)
        return {"S_AT": s_at, "S_AA": s_aa, "S_TT": s_tt}


class MMTBaseline(nn.Module):
    """Baseline 2: Lightweight Multi-Modal Transformer global encoder baseline."""
    def __init__(self, audio_in_dim: int = 768, text_in_dim: int = 768, shared_dim: int = 512):
        super().__init__()
        self.proj = SharedProjectionHead(audio_in_dim, text_in_dim, shared_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=shared_dim, nhead=4, dim_feedforward=1024, batch_first=True
        )
        self.audio_tf = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.text_tf = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, audio_feats: torch.Tensor, text_feats: torch.Tensor):
        f_a, f_t = self.proj(audio_feats, text_feats)
        g_a = safe_l2_normalize(self.audio_tf(f_a).mean(dim=1), dim=-1)
        g_t = safe_l2_normalize(self.text_tf(f_t).mean(dim=1), dim=-1)
        return {
            "S_AT": g_a @ g_t.T,
            "S_AA": g_a @ g_a.T,
            "S_TT": g_t @ g_t.T,
        }