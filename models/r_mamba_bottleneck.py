import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# 尝试导入官方 mamba_ssm CUDA 算子
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    HAS_MAMBA_SSM = True
except ImportError:
    selective_scan_fn = None
    HAS_MAMBA_SSM = False

if hasattr(torch, '_dynamo'):
    torch._dynamo.config.suppress_errors = True

_GEODESIC_SUBSAMPLE_SEED = 1234


# -------------------------------------------------------------
# Newton-Schulz Orthogonalization
# -------------------------------------------------------------
def newton_schulz_orthogonalization(F, n_iter=3, eps=1e-6):
    N = F.shape[1]
    gram0 = torch.matmul(F.transpose(-1, -2), F) / N
    lam = torch.linalg.eigvalsh(gram0.float()).amax(dim=-1, keepdim=True)
    lam = lam.to(F.dtype).clamp_min(eps)
    X = F / lam.sqrt().unsqueeze(-1)

    for _ in range(n_iter):
        gram = torch.matmul(X.transpose(-1, -2), X) / N
        X = 1.5 * X - 0.5 * torch.matmul(X, gram)

    return X * (F.norm() / (X.norm() + eps))


# -------------------------------------------------------------
# Parallel Selective Scan (Fallback for CPU / diagnostics / h0)
# -------------------------------------------------------------
def parallel_selective_scan(u, delta, A, B, C, D, return_hidden=False,
                            h0=None, return_full_state=False):
    B_batch, L, D_inner = u.shape
    S = B.shape[-1]

    a = torch.exp(delta.unsqueeze(-1) * A)
    b = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)

    n_levels = (L - 1).bit_length()
    for d in range(n_levels):
        stride = 2 ** d
        if stride >= L:
            break

        a_left = torch.cat([
            torch.ones(B_batch, stride, D_inner, S, device=a.device, dtype=a.dtype),
            a[:, :-stride]
        ], dim=1)
        b_left = torch.cat([
            torch.zeros(B_batch, stride, D_inner, S, device=b.device, dtype=b.dtype),
            b[:, :-stride]
        ], dim=1)

        b = a * b_left + b
        a = a_left * a

    h = b
    if h0 is not None:
        h = h + a * h0.unsqueeze(1)

    y = (h * C.unsqueeze(2)).sum(dim=-1)
    y = y + D * u

    if return_hidden:
        if return_full_state:
            return y, h
        return y, h.mean(dim=2)
    return y


# -------------------------------------------------------------
# Morton (Z-order) Encoding
# -------------------------------------------------------------
def _expand_bits(v):
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8))  & 0x0300F00F
    v = (v | (v << 4))  & 0x030C30C3
    v = (v | (v << 2))  & 0x09249249
    return v


def morton_encode(P, anchor):
    vec = P - anchor
    max_val = vec.abs().max(dim=1, keepdim=True)[0].clamp_min(1e-6)
    normalized = (vec / max_val + 1.0) / 2.0
    quantized = (normalized * 1023).long().clamp(0, 1023)
    x, y, z = quantized[..., 0], quantized[..., 1], quantized[..., 2]
    codes = _expand_bits(x) | (_expand_bits(y) << 1) | (_expand_bits(z) << 2)
    return codes.float()


def generate_sort_sequence_and_kappa(P, anchor, omu_module, sorting_mode):
    B, N = P.shape[0], P.shape[1]

    if sorting_mode == 'omu':
        return omu_module(P, anchor)

    if sorting_mode == 'random':
        seq = torch.stack([torch.randperm(N, device=P.device) for _ in range(B)])
    elif sorting_mode == 'xyz':
        vec = P - anchor
        keys = vec[..., 0] + vec[..., 1] * 1e-3 + vec[..., 2] * 1e-6
        seq = torch.argsort(keys, dim=-1)
    elif sorting_mode == 'morton':
        codes = morton_encode(P, anchor)
        seq = torch.argsort(codes, dim=-1)
    else:
        raise ValueError(f"Unknown sorting_mode: {sorting_mode}")

    _, _, kappa = omu_module(P, anchor)
    return seq, seq, kappa


# -------------------------------------------------------------
# Optimized Mamba Block (CUDA selective_scan_fn + Fallback)
# -------------------------------------------------------------
class Mamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, kappa_dim=2,
                 use_norm_residual=True, dt_min=1e-3, dt_max=1e-1,
                 dt_init_floor=1e-4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(self.d_model / 16)
        self.use_norm_residual = use_norm_residual

        self.norm = nn.LayerNorm(d_model) if use_norm_residual else nn.Identity()
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.activation = nn.SiLU()

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Stock Mamba dt initialization
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight,
                         -math.sqrt(3) * dt_init_std,
                         math.sqrt(3) * dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True

        # Curvature -> Δ modulation (zero-init)
        self.kappa_proj = nn.Linear(kappa_dim, self.d_inner, bias=True)
        nn.init.zeros_(self.kappa_proj.weight)
        nn.init.zeros_(self.kappa_proj.bias)

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x, kappa_seq=None, return_hidden=False,
                h0=None, return_full_state=False):
        B, L, D = x.shape
        residual = x

        x_norm = self.norm(x) if self.use_norm_residual else x
        x_and_res = self.in_proj(x_norm)
        x_in, res = x_and_res.split([self.d_inner, self.d_inner], dim=-1)

        # 1D causal convolution
        x_in = x_in.transpose(1, 2)
        x_in = self.conv1d(x_in)[:, :, :L]
        x_in = self.activation(x_in).transpose(1, 2)  # [B, L, D_inner]

        # S6 projections
        x_dbl = self.x_proj(x_in)
        dt, B_state, C_state = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt_pre_softplus = self.dt_proj(dt)

        if kappa_seq is not None:
            if kappa_seq.shape[-1] != self.kappa_proj.in_features:
                if kappa_seq.shape[-1] < self.kappa_proj.in_features:
                    pad = torch.zeros(B, L, self.kappa_proj.in_features - kappa_seq.shape[-1],
                                      device=kappa_seq.device, dtype=kappa_seq.dtype)
                    kappa_seq = torch.cat([kappa_seq, pad], dim=-1)
                else:
                    kappa_seq = kappa_seq[:, :, :self.kappa_proj.in_features]
            dt_pre_softplus = dt_pre_softplus + self.kappa_proj(kappa_seq)

        A = -torch.exp(self.A_log.float())  # [D_inner, d_state]

        # Fast path: 官方 CUDA selective_scan_fn（融合 softplus 与 SiLU 门控）
        use_cuda_scan = (
            HAS_MAMBA_SSM
            and x.is_cuda
            and (not return_hidden)
            and (h0 is None)
        )

        if use_cuda_scan:
            u_c = x_in.transpose(1, 2).contiguous()
            dt_c = dt_pre_softplus.transpose(1, 2).contiguous()
            B_c = B_state.transpose(1, 2).contiguous()
            C_c = C_state.transpose(1, 2).contiguous()
            z_c = res.transpose(1, 2).contiguous()

            y = selective_scan_fn(
                u_c, dt_c, A, B_c, C_c, self.D.float(),
                z=z_c, delta_bias=None, delta_softplus=True,
                return_last_state=False
            )
            y = y.transpose(1, 2).contiguous()
        else:
            dt = F.softplus(dt_pre_softplus)
            result = parallel_selective_scan(
                u=x_in, delta=dt, A=A.to(x_in.dtype), B=B_state, C=C_state, D=self.D,
                return_hidden=return_hidden, h0=h0,
                return_full_state=return_full_state
            )
            if return_hidden:
                y, h_seq = result
            else:
                y = result
            y = y * self.activation(res)

        y = self.out_proj(y)
        if self.use_norm_residual:
            y = y + residual

        if return_hidden:
            return y, h_seq
        return y


# -------------------------------------------------------------
# Virtual Anchoring
# -------------------------------------------------------------
def _normalized_entropy(p, dim):
    K = p.shape[dim]
    if K < 2:
        return torch.zeros_like(p.select(dim, 0))
    H = -(p * (p + 1e-9).log()).sum(dim=dim)
    return H / math.log(K)

class VirtualAnchoring(nn.Module):
    def __init__(self, d_model, use_curvature_anchor=False, use_anchor_xattn=True, topk=16):
        super().__init__()
        self.proj_p = nn.Linear(d_model, d_model)
        self.proj_q = nn.Linear(d_model, d_model)
        self.use_curvature_anchor = use_curvature_anchor
        self.use_anchor_xattn = use_anchor_xattn
        self.topk = topk
        if self.use_anchor_xattn:
            self.fuse_out = nn.Linear(d_model * 2, d_model, bias=True)
            # 仅零初始化输出层，proj_p/proj_q 保持默认 Kaiming 初始化，避免双零死锁
            nn.init.zeros_(self.fuse_out.weight)
            nn.init.zeros_(self.fuse_out.bias)

    def forward(self, P, Q, F_P, F_Q, kappa_P=None, kappa_Q=None, return_feats=False):
        B = F_P.shape[0]
        fp = self.proj_p(F_P)
        fq = self.proj_q(F_Q)

        corr_matrix = torch.matmul(fp, fq.transpose(-1, -2)) / (F_P.size(-1) ** 0.5)
        attn_P = torch.softmax(corr_matrix, dim=-1)
        attn_Q = torch.softmax(corr_matrix, dim=-2)
        w_P = 1.0 - _normalized_entropy(attn_P, dim=-1)
        w_Q = 1.0 - _normalized_entropy(attn_Q, dim=-2)

        w_P = w_P / (w_P.sum(dim=-1, keepdim=True) + 1e-6)
        w_Q = w_Q / (w_Q.sum(dim=-1, keepdim=True) + 1e-6)

        if self.use_curvature_anchor and kappa_P is not None and kappa_Q is not None:
            kp_P = kappa_P.mean(dim=-1)
            kp_Q = kappa_Q.mean(dim=-1)
            w_P = w_P * kp_P
            w_Q = w_Q * kp_Q
            w_P = w_P / (w_P.sum(dim=-1, keepdim=True) + 1e-6)
            w_Q = w_Q / (w_Q.sum(dim=-1, keepdim=True) + 1e-6)

        anchor_P = (P * w_P.unsqueeze(-1)).sum(dim=1, keepdim=True)
        anchor_Q = (Q * w_Q.unsqueeze(-1)).sum(dim=1, keepdim=True)

        if not return_feats:
            return anchor_P, anchor_Q

        # 复用 corr_matrix 做轻量 Top-k 跨云特征残差聚合
        if self.use_anchor_xattn:
            b_idx = torch.arange(B, device=F_P.device).view(B, 1, 1)

            # P <- Q
            k_q = min(self.topk, Q.shape[1])
            topk_val_p, topk_idx_p = torch.topk(corr_matrix, k_q, dim=-1)
            w_x_p = torch.softmax(topk_val_p, dim=-1)
            fq_agg = (w_x_p.unsqueeze(-1) * F_Q[b_idx, topk_idx_p]).sum(dim=2)
            F_P_out = F_P + self.fuse_out(torch.cat([F_P, fq_agg], dim=-1))

            # Q <- P
            corr_T = corr_matrix.transpose(-1, -2)
            k_p = min(self.topk, P.shape[1])
            topk_val_q, topk_idx_q = torch.topk(corr_T, k_p, dim=-1)
            w_x_q = torch.softmax(topk_val_q, dim=-1)
            fp_agg = (w_x_q.unsqueeze(-1) * F_P[b_idx, topk_idx_q]).sum(dim=2)
            F_Q_out = F_Q + self.fuse_out(torch.cat([F_Q, fp_agg], dim=-1))
        else:
            F_P_out, F_Q_out = F_P, F_Q

        return anchor_P, anchor_Q, F_P_out, F_Q_out

# -------------------------------------------------------------
# Orthogonal Manifold Unrolling (OMU)
# -------------------------------------------------------------
def _canonical_sign(V):
    idx = V.abs().argmax(dim=-2, keepdim=True)
    s = torch.gather(V, -2, idx).sign()
    s = torch.where(s == 0, torch.ones_like(s), s)
    return V * s


class OrthogonalManifoldUnrolling(nn.Module):
    def __init__(self, k_neighbors=10, use_geodesic=True, ring_width=0.15):
        super().__init__()
        self.k_neighbors = k_neighbors
        self.use_geodesic = use_geodesic
        self.ring_width = ring_width
        self._last_d_geo = None

    def compute_geodesic_distance(self, P, anchor):
        B, N, _ = P.shape
        device = P.device
        dtype = P.dtype
        MAX_GEODESIC_PTS = 4096

        if N > MAX_GEODESIC_PTS:
            _g = torch.Generator(device='cpu').manual_seed(_GEODESIC_SUBSAMPLE_SEED)
            idx_sub = torch.randperm(N, generator=_g).to(device)[:MAX_GEODESIC_PTS]
            P_sub = P[:, idx_sub, :]
            do_interpolate = True
        else:
            P_sub = P
            do_interpolate = False

        B, S, _ = P_sub.shape
        dist_mat = torch.cdist(P_sub, P_sub)
        k = min(self.k_neighbors, S - 1)
        _, nn_idx = torch.topk(dist_mat, k + 1, dim=-1, largest=False)
        d_nn = torch.gather(dist_mat, 2, nn_idx)

        d_geo_list = []
        for b in range(B):
            nn_b = nn_idx[b]
            anc = anchor[b, 0]
            pts_sub = P_sub[b]
            dist_to_anc = torch.norm(pts_sub - anc.unsqueeze(0), dim=-1)
            anchor_idx = dist_to_anc.argmin().item()

            ar = torch.arange(S, device=device).unsqueeze(1).expand_as(nn_b)
            keep = ar != nn_b
            rows = ar[keep].cpu().numpy()
            cols = nn_b[keep].cpu().numpy()
            data = d_nn[b][keep].detach().cpu().numpy()

            adj = csr_matrix((data, (rows, cols)), shape=(S, S))
            adj = adj.maximum(adj.T)

            try:
                d_geo_sub = dijkstra(adj, indices=anchor_idx)
                unreachable = np.isinf(d_geo_sub)
                if unreachable.any():
                    euclidean_d = dist_to_anc.detach().cpu().numpy()
                    d_geo_sub[unreachable] = euclidean_d[unreachable] * 2.0
            except Exception as e:
                if not getattr(self, '_warned_geo_fallback', False):
                    print('[OMU] geodesic fallback to Euclidean (%s: %s)'
                          % (type(e).__name__, e))
                    self._warned_geo_fallback = True
                d_geo_sub = dist_to_anc.detach().cpu().numpy() * 1.5

            d_geo_sub = torch.from_numpy(d_geo_sub).to(device=device, dtype=dtype)

            if do_interpolate:
                cross_dist = torch.cdist(P[b:b+1], P_sub[b:b+1]).squeeze(0)
                _, nn_to_sub = cross_dist.min(dim=-1)
                d_geo_list.append(d_geo_sub[nn_to_sub])
            else:
                d_geo_list.append(d_geo_sub)

        return torch.stack(d_geo_list, dim=0)

    def compute_local_curvature(self, P, anchor):
        B, N, _ = P.shape
        vec = P - anchor

        if self.use_geodesic:
            d_geo = self.compute_geodesic_distance(P, anchor)
        else:
            d_geo = torch.norm(vec, p=2, dim=-1)

        cov_g = torch.matmul(vec.transpose(-1, -2), vec) / N
        _, V_g = torch.linalg.eigh(cov_g.float())
        V_g = _canonical_sign(V_g.to(vec.dtype))
        n_vec = V_g[:, :, 0].unsqueeze(1)
        ref_axis = V_g[:, :, 1].unsqueeze(1)
        proj = vec - (vec * n_vec).sum(dim=-1, keepdim=True) * n_vec
        y_axis = torch.linalg.cross(n_vec, ref_axis, dim=-1)
        x_comp = (proj * ref_axis).sum(dim=-1)
        y_comp = (proj * y_axis).sum(dim=-1)
        theta_m = torch.atan2(y_comp, x_comp)

        K_local = min(30, N - 1)
        if N <= 40:
            L_g = torch.linalg.eigvalsh(cov_g.float()).to(vec.dtype)
            total_var_g = L_g.sum(dim=-1, keepdim=True) + 1e-6
            kappa1_g = L_g[:, 1] / total_var_g.squeeze(-1)
            kappa2_g = L_g[:, 2] / total_var_g.squeeze(-1)
            kappa = torch.stack([
                kappa1_g.unsqueeze(-1).expand(B, N),
                kappa2_g.unsqueeze(-1).expand(B, N),
            ], dim=-1)
            return d_geo, theta_m, kappa

        dist_mat = torch.cdist(P, P)
        _, nn_idx = torch.topk(dist_mat, K_local + 1, dim=-1, largest=False)
        nn_idx = nn_idx[:, :, 1:]
        B_idx = torch.arange(B, device=P.device).view(B, 1, 1).expand(B, N, K_local)
        knn_pts = P[B_idx, nn_idx.long()]
        local_mean = knn_pts.mean(dim=2, keepdim=True)
        local_vec = knn_pts - local_mean
        local_cov = torch.matmul(local_vec.transpose(-1, -2), local_vec) / K_local

        L, _ = torch.linalg.eigh(local_cov.float())
        L = L.to(vec.dtype)
        total_var = L.sum(dim=-1).clamp_min(1e-6)
        kappa1 = L[:, :, 1] / total_var
        kappa2 = L[:, :, 2] / total_var
        kappa = torch.stack([kappa1, kappa2], dim=-1)

        return d_geo, theta_m, kappa

    def forward(self, P, anchor):
        d_geo, theta_m, kappa = self.compute_local_curvature(P, anchor)
        self._last_d_geo = d_geo

        #val_spiral = d_geo * 1e4 + theta_m
        #seq_spiral = torch.argsort(val_spiral, dim=-1)
        ring_width = self.ring_width
        ring_id = torch.floor(d_geo / ring_width)
        theta_pos = theta_m + math.pi  # [-π, π] -> [0, 2π]
        theta_snake = torch.where(
            (ring_id.long() % 2) == 1,
            2.0 * math.pi - theta_pos,
            theta_pos
        )
        val_spiral = ring_id * 10.0 + theta_snake  # 10.0 > 2π，确保不同环绝不交叉
        seq_spiral = torch.argsort(val_spiral, dim=-1)
        val_radial = theta_m * 1e4 + d_geo
        seq_radial = torch.argsort(val_radial, dim=-1)

        return seq_spiral, seq_radial, kappa


# -------------------------------------------------------------
# Continuous Positional Encoding (CPE)
# -------------------------------------------------------------
class CPE(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(5, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, P, anchor):
        B, N, _ = P.shape
        vec = P - anchor
        d_geo = torch.norm(vec, dim=-1, keepdim=True)

        vec_norm = vec / (d_geo.clamp_min(1e-4).mean(dim=1, keepdim=True) + 1e-4)
        d_norm = d_geo / (d_geo.mean(dim=1, keepdim=True) + 1e-4)

        cov = vec.transpose(-1, -2) @ vec / N
        _, V = torch.linalg.eigh(cov.float())
        V = V.to(vec.dtype)
        ref = V[:, :, 1]
        y_axis = torch.linalg.cross(V[:, :, 0], ref, dim=-1)
        x_proj = (vec * ref.unsqueeze(1)).sum(-1, keepdim=True)
        y_proj = (vec * y_axis.unsqueeze(1)).sum(-1, keepdim=True)
        theta = torch.atan2(y_proj, x_proj)

        spatial = torch.cat([vec_norm, d_norm, theta], dim=-1)
        return self.norm(self.mlp(spatial))


# -------------------------------------------------------------
# Curvature-Adaptive Intra-Mamba & BiIntraMamba
# -------------------------------------------------------------
class CurvatureAdaptiveIntraMamba(nn.Module):
    def __init__(self, d_model, d_state=16, use_norm_residual=True):
        super().__init__()
        self.use_norm_residual = use_norm_residual
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                           expand=2, kappa_dim=2, use_norm_residual=use_norm_residual)

    def forward(self, F_seq, kappa_seq):
        return self.mamba(F_seq, kappa_seq=kappa_seq)


class BiIntraMamba(nn.Module):
    def __init__(self, d_model, d_state=16, use_norm_residual=True):
        super().__init__()
        self.use_norm_residual = use_norm_residual
        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                               expand=2, kappa_dim=2, use_norm_residual=use_norm_residual)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                               expand=2, kappa_dim=2, use_norm_residual=use_norm_residual)

    def forward(self, F_seq, kappa_seq):
        out_fwd = self.mamba_fwd(F_seq, kappa_seq=kappa_seq)
        out_bwd = self.mamba_bwd(torch.flip(F_seq, dims=[1]),
                                 kappa_seq=torch.flip(kappa_seq, dims=[1])
                                 if kappa_seq is not None else None)
        return (out_fwd + torch.flip(out_bwd, dims=[1])) / 2.0


# -------------------------------------------------------------
# Curvature-Guided R-Mamba Bottleneck
# -------------------------------------------------------------
_DUAL_FUSE_INIT = -3.0


class CurvatureGuidedRMambaBottleneck(nn.Module):
    def __init__(self, d_model=256, d_state=16,
                 use_cpe=False, use_bi_intra=False,
                 use_newton_schulz=True, use_geodesic=True,
                 use_boundary_indicator=True,
                 use_torch_compile=False,
                 enable_stage4=True,
                 sorting_mode='omu',
                 use_intra_mamba=True,
                 use_norm_residual=True,
                 use_state_guided_corr=False,
                 use_curvature_anchor=False,
                 use_omu_order_cross='off',
                 scan_grad_checkpoint=None,
                 seam_at_anchor=False,
                 omu_ring_width=0.15):
        super().__init__()
        self.d_model = d_model
        self.sorting_mode = sorting_mode
        self.use_cpe = use_cpe
        self.use_intra_mamba = use_intra_mamba
        self.use_omu_order_cross = use_omu_order_cross
        self.seam_at_anchor = seam_at_anchor
        self.order_gate = None
        self.fuse_gate = None

        # 有 CUDA 算子时默认关闭 grad checkpoint，避免多余的重计算开销
        if scan_grad_checkpoint is None:
            self.scan_grad_checkpoint = not HAS_MAMBA_SSM
        else:
            self.scan_grad_checkpoint = scan_grad_checkpoint

        self.use_norm_residual = use_norm_residual
        self.use_state_guided_corr = use_state_guided_corr
        self.use_curvature_anchor = use_curvature_anchor
        self.last_h_P = None
        self.last_h_Q = None
        self.use_bi_intra = use_bi_intra
        self.use_newton_schulz = use_newton_schulz
        self.use_geodesic = use_geodesic
        self.use_boundary_indicator = use_boundary_indicator
        self.use_torch_compile = use_torch_compile
        self.enable_stage4 = enable_stage4

        self.ablate_pq = 'full'
        self.ablate_qp = 'full'
        self.pq_state_scale = 1.0
        self.qp_state_scale = 1.0
        self.pq_mismatch_state = None
        self.qp_mismatch_state = None

        self.keep_raw_states = False
        self.last_state_P_pure = None
        self.last_state_Q_ctx = None
        self.last_state_Q_pure = None
        self.last_state_P_ctx = None
        self.last_state_Q_ablated = None
        self.last_hP_state = None
        self.last_hQ_state = None

        self.anchoring = VirtualAnchoring(d_model, use_curvature_anchor=use_curvature_anchor)
        self.omu = OrthogonalManifoldUnrolling(
            k_neighbors=10, use_geodesic=use_geodesic, ring_width=omu_ring_width)
        self.cpe = CPE(d_model) if use_cpe else None
        self.intra_proj = nn.Linear(2 * d_model, d_model)

        if enable_stage4:
            if use_intra_mamba:
                self.intra_mamba_spiral = CurvatureAdaptiveIntraMamba(
                    d_model, d_state, use_norm_residual=self.use_norm_residual)
                self.intra_mamba_radial = CurvatureAdaptiveIntraMamba(
                    d_model, d_state, use_norm_residual=self.use_norm_residual)

                self.intra_fusion_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                                              expand=2, kappa_dim=2, use_norm_residual=self.use_norm_residual)
                self.intra_fusion_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                                              expand=2, kappa_dim=2, use_norm_residual=self.use_norm_residual)

                self.boundary_gate_intra = nn.Linear(1, d_model, bias=True)
                self.boundary_output_gate_intra = nn.Linear(1, d_model, bias=True)
                nn.init.normal_(self.boundary_gate_intra.weight, std=1e-4)
                nn.init.zeros_(self.boundary_gate_intra.bias)
                nn.init.normal_(self.boundary_output_gate_intra.weight, std=1e-4)
                nn.init.zeros_(self.boundary_output_gate_intra.bias)

            self.cross_mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                                         expand=2, kappa_dim=2, use_norm_residual=self.use_norm_residual)
            self.cross_mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=4,
                                         expand=2, kappa_dim=2, use_norm_residual=self.use_norm_residual)

        if enable_stage4 and use_torch_compile and hasattr(torch, 'compile') and not HAS_MAMBA_SSM:
            if hasattr(self, 'intra_mamba_spiral') and hasattr(self.intra_mamba_spiral, 'mamba'):
                self.intra_mamba_spiral.mamba = torch.compile(self.intra_mamba_spiral.mamba, dynamic=True)
            if hasattr(self, 'intra_mamba_radial') and hasattr(self.intra_mamba_radial, 'mamba'):
                self.intra_mamba_radial.mamba = torch.compile(self.intra_mamba_radial.mamba, dynamic=True)
            if hasattr(self, 'intra_fusion_fwd'):
                self.intra_fusion_fwd = torch.compile(self.intra_fusion_fwd, dynamic=True)
                self.intra_fusion_bwd = torch.compile(self.intra_fusion_bwd, dynamic=True)
            if hasattr(self, 'cross_mamba_fwd'):
                self.cross_mamba_fwd = torch.compile(self.cross_mamba_fwd, dynamic=True)
                self.cross_mamba_bwd = torch.compile(self.cross_mamba_bwd, dynamic=True)

        if enable_stage4 and use_boundary_indicator:
            self.boundary_gate = nn.Linear(1, d_model, bias=True)
            self.boundary_output_gate = nn.Linear(1, d_model, bias=True)
            nn.init.normal_(self.boundary_gate.weight, std=1e-4)
            nn.init.zeros_(self.boundary_gate.bias)
            nn.init.normal_(self.boundary_output_gate.weight, std=1e-4)
            nn.init.zeros_(self.boundary_output_gate.bias)

        if enable_stage4 and use_omu_order_cross == 'dual':
            _rng_state = torch.get_rng_state()
            self.order_gate = nn.Linear(1, d_model, bias=True)
            nn.init.normal_(self.order_gate.weight, std=1e-4)
            nn.init.zeros_(self.order_gate.bias)
            self.fuse_gate = nn.Parameter(torch.full((d_model,), _DUAL_FUSE_INIT))
            torch.set_rng_state(_rng_state)

    def _run_scan(self, mamba, seq, kappa, **kw):
        if self.training and self.scan_grad_checkpoint:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(lambda x, k, **kwargs: mamba(x, kappa_seq=k, **kwargs),
                              seq, kappa, use_reentrant=False, **kw)
        return mamba(seq, kappa_seq=kappa, **kw)

    def _scan_segmented(self, mamba, seq, kappa, mode, mismatch_state, n_first, scale=1.0):
        need_states = self.keep_raw_states or self.use_state_guided_corr

        if mode == 'full':
            if not need_states:
                return self._run_scan(mamba, seq, kappa), None, None
            out, h = self._run_scan(mamba, seq, kappa, return_hidden=True,
                                    return_full_state=True)
            return out, h[:, n_first - 1], h[:, n_first:]

        seg1, h1 = mamba(seq[:, :n_first], kappa_seq=kappa[:, :n_first],
                         return_hidden=True, return_full_state=True)
        h1_final = h1[:, -1]

        if mode == 'fullsplit':
            h0 = h1_final
        elif mode == 'cut':
            h0 = None
        elif mode == 'mismatch':
            if mismatch_state is None:
                raise RuntimeError("ablate mode 'mismatch' requires a mismatch state.")
            h0 = mismatch_state
        else:
            raise ValueError(f'unknown ablate mode: {mode!r}')

        if h0 is not None and scale != 1.0:
            h0 = h0 * scale

        seg2, h2 = mamba(seq[:, n_first:], kappa_seq=kappa[:, n_first:],
                         return_hidden=True, return_full_state=True, h0=h0)
        return torch.cat([seg1, seg2], dim=1), h1_final, h2

    def forward(self, P, Q, F_P, F_Q):
        B, N, C = F_P.shape
        _, M, _ = F_Q.shape

        if self.use_curvature_anchor:
            fallback_P = P.mean(dim=1, keepdim=True)
            fallback_Q = Q.mean(dim=1, keepdim=True)
            _, _, kappa_anchor_P = self.omu.compute_local_curvature(P, fallback_P)
            _, _, kappa_anchor_Q = self.omu.compute_local_curvature(Q, fallback_Q)
        else:
            kappa_anchor_P = None
            kappa_anchor_Q = None

        #anchor_P, anchor_Q = self.anchoring(P, Q, F_P, F_Q,
         #                                   kappa_P=kappa_anchor_P,
          #
        anchor_P, anchor_Q, F_P, F_Q = self.anchoring(
            P, Q, F_P, F_Q,
            kappa_P=kappa_anchor_P,
            kappa_Q=kappa_anchor_Q,
            return_feats=True)                                    
            #kappa_Q=kappa_anchor_Q)
        self.last_anchor_P = anchor_P
        self.last_anchor_Q = anchor_Q

        if self.use_newton_schulz:
            F_P_omu = newton_schulz_orthogonalization(F_P, n_iter=3)
            F_Q_omu = newton_schulz_orthogonalization(F_Q, n_iter=3)
        else:
            F_P_omu = F_P
            F_Q_omu = F_Q

        if self.use_cpe and self.cpe is not None:
            F_P_omu = F_P_omu + self.cpe(P, anchor_P)
            F_Q_omu = F_Q_omu + self.cpe(Q, anchor_Q)

        seq_spiral_P, seq_radial_P, kappa_P = generate_sort_sequence_and_kappa(
            P, anchor_P, self.omu, self.sorting_mode)
        self._last_d_geo_P = self.omu._last_d_geo

        seq_spiral_Q, seq_radial_Q, kappa_Q = generate_sort_sequence_and_kappa(
            Q, anchor_Q, self.omu, self.sorting_mode)
        self._last_d_geo_Q = self.omu._last_d_geo

        self._last_omu_features_P = F_P_omu
        self._last_omu_features_Q = F_Q_omu
        self._last_seq_spiral_P = seq_spiral_P
        self._last_seq_spiral_Q = seq_spiral_Q

        if (self.seam_at_anchor and self.sorting_mode == 'omu'
                and seq_spiral_P is not None):
            seq_cross_P = torch.flip(seq_spiral_P, dims=[1])
        else:
            seq_cross_P = seq_spiral_P
        seq_cross_R_P = seq_radial_P
        seq_cross_Q = seq_spiral_Q
        seq_cross_R_Q = seq_radial_Q
        self._last_seq_cross_P = seq_cross_P

        if not self.enable_stage4:
            F_P_out = self.intra_proj(torch.cat([F_P_omu, F_P_omu], dim=-1))
            F_Q_out = self.intra_proj(torch.cat([F_Q_omu, F_Q_omu], dim=-1))
            return F_P_out, F_Q_out

        def apply_seq(seq_indices, F, kappa):
            batch_idx = torch.arange(B, device=F.device).unsqueeze(-1).expand(B, F.shape[1])
            return F[batch_idx, seq_indices], kappa[batch_idx, seq_indices]

        def inverse_seq(seq_indices, F_seq):
            B2, N_seq, _ = F_seq.shape
            out = torch.zeros_like(F_seq)
            batch_idx = torch.arange(B2, device=F_seq.device).unsqueeze(-1).expand(B2, N_seq)
            out[batch_idx, seq_indices] = F_seq
            return out

        def intra_fusion_pass(F_omu, seq_spiral, seq_radial, kappa):
            F_spiral, kp_spiral = apply_seq(seq_spiral, F_omu, kappa)
            F_radial, kp_radial = apply_seq(seq_radial, F_omu, kappa)

            F_spiral_out = self.intra_mamba_spiral(F_spiral, kp_spiral)
            F_radial_out = self.intra_mamba_radial(F_radial, kp_radial)

            F_intra_joint = torch.cat([F_spiral_out, F_radial_out], dim=1)
            B2, N2, _ = F_intra_joint.shape
            N_half = N2 // 2

            b_intra = torch.cat([
                torch.zeros(B2, N_half, 1, device=F_intra_joint.device, dtype=F_intra_joint.dtype),
                torch.ones(B2, N_half, 1, device=F_intra_joint.device, dtype=F_intra_joint.dtype),
            ], dim=1)

            F_intra_joint = F_intra_joint + self.boundary_gate_intra(b_intra)
            kappa_intra_joint = torch.cat([kp_spiral, kp_radial], dim=1)

            F_intra_fwd = self.intra_fusion_fwd(F_intra_joint, kappa_seq=kappa_intra_joint)
            F_intra_bwd = self.intra_fusion_bwd(
                torch.flip(F_intra_joint, dims=[1]),
                kappa_seq=torch.flip(kappa_intra_joint, dims=[1]))
            F_intra_bwd = torch.flip(F_intra_bwd, dims=[1])

            F_intra_out = (F_intra_fwd + F_intra_bwd) * torch.sigmoid(self.boundary_output_gate_intra(b_intra))
            F_spiral_orig = inverse_seq(seq_spiral, F_intra_out[:, :N_half, :])
            F_radial_orig = inverse_seq(seq_radial, F_intra_out[:, N_half:, :])

            return self.intra_proj(torch.cat([F_spiral_orig, F_radial_orig], dim=-1))

        if self.use_intra_mamba:
            F_P_pure = intra_fusion_pass(F_P_omu, seq_spiral_P, seq_radial_P, kappa_P)
            F_Q_pure = intra_fusion_pass(F_Q_omu, seq_spiral_Q, seq_radial_Q, kappa_Q)
        else:
            F_P_pure = F_P_omu
            F_Q_pure = F_Q_omu

        if self.use_omu_order_cross not in ('off', 'spiral', 'radial', 'dual'):
            raise ValueError('use_omu_order_cross must be "off", "spiral", "radial" or "dual"')

        if self.use_boundary_indicator:
            b_t = torch.cat([
                torch.zeros(B, N, 1, device=F_P_pure.device, dtype=F_P_pure.dtype),
                torch.ones(B, M, 1, device=F_P_pure.device, dtype=F_P_pure.dtype),
            ], dim=1)

        def cross_path(seq_P, seq_Q, order_id):
            if seq_P is None:
                F_P_scan, kp_P_scan = F_P_pure, kappa_P
                F_Q_scan, kp_Q_scan = F_Q_pure, kappa_Q
            else:
                F_P_scan, kp_P_scan = apply_seq(seq_P, F_P_pure, kappa_P)
                F_Q_scan, kp_Q_scan = apply_seq(seq_Q, F_Q_pure, kappa_Q)

            F_Joint = torch.cat([F_P_scan, F_Q_scan], dim=1)
            kappa_joint = torch.cat([kp_P_scan, kp_Q_scan], dim=1)

            if self.use_boundary_indicator:
                F_Joint = F_Joint + self.boundary_gate(b_t)

            if self.order_gate is not None:
                F_Joint = F_Joint + self.order_gate(
                    torch.full((B, F_Joint.shape[1], 1), float(order_id),
                               device=F_Joint.device, dtype=F_Joint.dtype))

            F_cross_fwd, hP_state, hQ_abl = self._scan_segmented(
                self.cross_mamba_fwd, F_Joint, kappa_joint,
                self.ablate_pq, self.pq_mismatch_state, N,
                scale=self.pq_state_scale)

            F_Joint_flip = torch.flip(F_Joint, dims=[1])
            kappa_flip = torch.flip(kappa_joint, dims=[1])
            F_cross_bwd_flip, hQ_state, _ = self._scan_segmented(
                self.cross_mamba_bwd, F_Joint_flip, kappa_flip,
                self.ablate_qp, self.qp_mismatch_state, M,
                scale=self.qp_state_scale)
            F_cross_bwd = torch.flip(F_cross_bwd_flip, dims=[1])

            if order_id == 0:
                if self.keep_raw_states:
                    self.last_hP_state = hP_state.detach().clone()
                    self.last_hQ_state = hQ_state.detach().clone()
                    self.last_state_Q_ablated = hQ_abl.detach()

                if self.use_state_guided_corr or self.keep_raw_states:
                    _, h_fwd_full = self.cross_mamba_fwd(
                        F_Joint, kappa_seq=kappa_joint, return_hidden=True,
                        return_full_state=True)
                    _, h_bwd_full_flip = self.cross_mamba_bwd(
                        F_Joint_flip, kappa_seq=kappa_flip, return_hidden=True,
                        return_full_state=True)

                    h_bwd_full = torch.flip(h_bwd_full_flip, dims=[1])
                    del h_bwd_full_flip

                    h_fwd = h_fwd_full.mean(dim=2)
                    h_bwd = h_bwd_full.mean(dim=2)
                    self._cross_h_fwd = h_fwd
                    self._cross_h_bwd = h_bwd

                    if self.use_state_guided_corr:
                        self.last_h_P = (h_fwd[:, :N, :] + h_bwd[:, :N, :]) / 2
                        self.last_h_Q = (h_fwd[:, N:, :] + h_bwd[:, N:, :]) / 2
                        if seq_P is not None:
                            self.last_h_P = inverse_seq(seq_P, self.last_h_P)
                            self.last_h_Q = inverse_seq(seq_Q, self.last_h_Q)

                    if self.keep_raw_states:
                        self.last_state_P_pure = h_fwd_full[:, :N]
                        self.last_state_Q_ctx = h_fwd_full[:, N:]
                        self.last_state_P_ctx = h_bwd_full[:, :N]
                        self.last_state_Q_pure = h_bwd_full[:, N:]

            F_Joint_out = F_cross_fwd + F_cross_bwd
            if self.use_boundary_indicator:
                F_Joint_out = F_Joint_out * torch.sigmoid(self.boundary_output_gate(b_t))
            return F_Joint_out

        def unpermute(F_out, seq_P, seq_Q):
            if seq_P is None:
                return F_out[:, :N, :], F_out[:, N:, :]
            return (inverse_seq(seq_P, F_out[:, :N, :]),
                    inverse_seq(seq_Q, F_out[:, N:, :]))

        if self.use_omu_order_cross == 'dual':
            F_out_S = cross_path(seq_cross_P, seq_cross_Q, 0)
            F_out_R = cross_path(seq_cross_R_P, seq_cross_R_Q, 1)
            F_P_S, F_Q_S = unpermute(F_out_S, seq_cross_P, seq_cross_Q)
            F_P_R, F_Q_R = unpermute(F_out_R, seq_cross_R_P, seq_cross_R_Q)
            w_R = torch.sigmoid(self.fuse_gate).view(1, 1, -1)
            F_P_out = F_P_S + w_R * (F_P_R - F_P_S)
            F_Q_out = F_Q_S + w_R * (F_Q_R - F_Q_S)
        elif self.use_omu_order_cross == 'spiral':
            F_Joint_out = cross_path(seq_cross_P, seq_cross_Q, 0)
            F_P_out, F_Q_out = unpermute(F_Joint_out, seq_cross_P, seq_cross_Q)
        elif self.use_omu_order_cross == 'radial':
            F_Joint_out = cross_path(seq_cross_R_P, seq_cross_R_Q, 0)
            F_P_out, F_Q_out = unpermute(F_Joint_out, seq_cross_R_P, seq_cross_R_Q)
        else:
            F_Joint_out = cross_path(None, None, 0)
            F_P_out, F_Q_out = unpermute(F_Joint_out, None, None)

        return F_P_out, F_Q_out
