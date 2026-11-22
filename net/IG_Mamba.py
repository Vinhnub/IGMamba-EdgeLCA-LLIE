import math
import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

# Automatically use mamba_ssm CUDA kernel when available; otherwise fall back to pure PyTorch.
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    HAS_MAMBA_CUDA = True
except ImportError:
    HAS_MAMBA_CUDA = False


def to_3d(x: torch.Tensor) -> torch.Tensor:
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim: int, LayerNorm_type: str = 'BiasFree'):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            h, w = x.shape[-2:]
            return to_4d(self.body(to_3d(x)), h, w)
        return self.body(x)


class FeedForward(nn.Module):
    """Gated Depthwise Feed-Forward Network (GDFN)."""

    def __init__(self, dim: int, ffn_expansion_factor: float = 2.0, bias: bool = False):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


def selective_scan_ref_pytorch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor = None,
    delta_bias: torch.Tensor = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """Reference Pure-PyTorch selective scan fallback when mamba_ssm CUDA is unavailable."""
    b, d, l = u.shape
    n = A.shape[1]

    if delta_bias is not None:
        delta = delta + delta_bias.unsqueeze(0).unsqueeze(-1)
    if delta_softplus:
        delta = F.softplus(delta)

    if B.dim() == 4:
        B = B.squeeze(1)
    if C.dim() == 4:
        C = C.squeeze(1)

    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)

    ys = []
    x_state = torch.zeros(b, d, n, device=u.device, dtype=u.dtype)
    for i in range(l):
        x_state = deltaA[:, :, i, :] * x_state + deltaB_u[:, :, i, :]
        y_i = torch.einsum('bdn,bn->bd', x_state, C[:, :, i])
        ys.append(y_i)

    y = torch.stack(ys, dim=-1)
    if D is not None:
        y = y + u * D.unsqueeze(0).unsqueeze(-1)
    return y


class IG_Attention(nn.Module):
    """
    Illumination-Guided 2D Selective State-Space Attention (IG_Attention).

    Refactored for mathematical rigor and zero dead parameters:
    - Eliminates the unused second half of `in_proj_i` (`d_inner * 2` -> `d_inner`),
      removing 108,864 dead parameters across the 6-stage network.
    - Removes the mathematically vacuous `dark_focus` sign flip (`-tanh(Wx+b) == tanh(-Wx-b)`);
      focusing behavior is governed purely by `FocusingGradientLoss` as formulated in Eq. (21)-(22).
    - Uses direction-specific modulation projections across K=4 scanning trajectories
      (`i_mod_proj_weight` of shape [K, mod_dim, d_inner]), avoiding redundant 4x shared
      computation while allowing distinct modulation along opposite illumination transitions.
    - Removes unnecessary `window_size=2` padding since 4-way scanning handles arbitrary (H, W).
    - Supports clean `use_delta_mod` and `use_c_mod` ablation flags with zero unused parameters.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
        use_delta_mod: bool = True,
        use_c_mod: bool = True,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.K = 4
        self.use_delta_mod = use_delta_mod
        self.use_c_mod = use_c_mod
        self.mod_dim = (self.dt_rank if use_delta_mod else 0) + (self.d_state if use_c_mod else 0)

        # 1. Chrominance (HV) branch preprocessing: Linear -> split (u, z) -> DWConv3x3 + SiLU
        self.in_proj_hv = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d_hv = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act_hv = nn.SiLU()

        # 2. Intensity (I) guidance branch preprocessing (allocated only if modulation is enabled)
        if self.mod_dim > 0:
            self.in_proj_i = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
            self.conv2d_i = nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )
            self.act_i = nn.SiLU()

            # Direction-specific modulation projections for K=4 scan trajectories
            i_mod_projs = [
                nn.Linear(self.d_inner, self.mod_dim, bias=True, **factory_kwargs)
                for _ in range(self.K)
            ]
            self.i_mod_proj_weight = nn.Parameter(
                torch.stack([p.weight for p in i_mod_projs], dim=0)
            )
            self.i_mod_proj_bias = nn.Parameter(
                torch.stack([p.bias for p in i_mod_projs], dim=0)
            )
            del i_mod_projs

        # 3. Base SSM parameters for K=4 scanning directions
        x_projs = [
            nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in x_projs], dim=0))
        del x_projs

        dt_projs = [
            self._dt_init(
                self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                **factory_kwargs,
            )
            for _ in range(self.K)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_projs], dim=0))
        del dt_projs

        self.A_logs = self._A_log_init(self.d_state, self.d_inner, copies=self.K, merge=True)
        self.Ds = self._D_init(self.d_inner, copies=self.K, merge=True)

        # 4. Output normalization, SiLU gating, and projection
        self.out_norm_hv = nn.LayerNorm(self.d_inner)
        self.out_proj_hv = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    @staticmethod
    def _dt_init(
        dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
        dt_init_floor=1e-4, **factory_kwargs,
    ):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = (dt_rank ** -0.5) * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"Unsupported dt_init: {dt_init}")

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def _A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def _D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    @staticmethod
    def _get_four_scans(x: torch.Tensor) -> torch.Tensor:
        """
        Flatten 2D feature map [B, C, H, W] along K=4 scanning trajectories:
        0: row-major forward, 1: row-major reversed,
        2: column-major forward, 3: column-major reversed.
        Returns [B, 4, C, H*W].
        """
        B, C, H, W = x.shape
        L = H * W
        scan1 = x.reshape(B, C, L)
        scan2 = x.flip(-1).flip(-2).reshape(B, C, L)
        scan3 = x.transpose(-1, -2).contiguous().reshape(B, C, L)
        scan4 = x.transpose(-1, -2).flip(-1).flip(-2).contiguous().reshape(B, C, L)
        return torch.stack([scan1, scan2, scan3, scan4], dim=1)

    @staticmethod
    def _merge_four_scans(y_scans: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Inverse 4-way scan folding [B, 4, C, H*W] -> [B, C, H, W]."""
        B, _, C, _ = y_scans.shape
        y1 = y_scans[:, 0].reshape(B, C, H, W)
        y2 = y_scans[:, 1].reshape(B, C, H, W).flip(-1).flip(-2)
        y3 = y_scans[:, 2].reshape(B, C, W, H).transpose(-1, -2)
        y4 = y_scans[:, 3].reshape(B, C, W, H).flip(-1).flip(-2).transpose(-1, -2)
        return y1 + y2 + y3 + y4

    def forward(self, visible: torch.Tensor, infrared: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visible:  Chrominance (HV) features [B, C, H, W]
            infrared: Intensity (I) guidance features [B, C, H, W]
        """
        B, _, H, W = visible.shape
        L = H * W

        # 1. Chrominance input projection, gating split, and local DWConv
        x_vis = rearrange(visible, 'b c h w -> b h w c')
        x_vis, z_vis = self.in_proj_hv(x_vis).chunk(2, dim=-1)
        x_vis = self.act_hv(self.conv2d_hv(x_vis.permute(0, 3, 1, 2).contiguous()))

        # 2. 4-way scan and base SSM parameters from HV stream
        xs_hv = self._get_four_scans(x_vis)  # [B, K, d_inner, L]
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs_hv, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        # 3. Direction-specific Illumination-Guided modulation of Delta and C
        if self.mod_dim > 0:
            x_inf = rearrange(infrared, 'b c h w -> b h w c')
            x_inf = self.in_proj_i(x_inf)
            x_inf = self.act_i(self.conv2d_i(x_inf.permute(0, 3, 1, 2).contiguous()))
            xs_i = self._get_four_scans(x_inf)  # [B, K, d_inner, L]

            i_mod = torch.einsum("b k d l, k c d -> b k c l", xs_i, self.i_mod_proj_weight)
            i_mod = torch.tanh(i_mod + self.i_mod_proj_bias.unsqueeze(0).unsqueeze(-1))

            offset = 0
            if self.use_delta_mod:
                dts = dts + i_mod[:, :, offset : offset + self.dt_rank, :]
                offset += self.dt_rank
            if self.use_c_mod:
                Cs = Cs + i_mod[:, :, offset : offset + self.d_state, :]

        # 4. Expand low-rank step size to d_inner
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        # 5. Selective scan (fp32 for numerical stability in recurrence)
        xs_scan = xs_hv.float().contiguous().view(B, -1, L)
        dts_scan = dts.float().contiguous().view(B, -1, L)
        Bs_scan = Bs.float().contiguous().view(B, self.K, -1, L)
        Cs_scan = Cs.float().contiguous().view(B, self.K, -1, L)

        Ds_vec = self.Ds.float().view(-1)
        As_mat = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_bias_vec = self.dt_projs_bias.float().view(-1)

        if HAS_MAMBA_CUDA and xs_scan.is_cuda:
            out_y = selective_scan_fn(
                xs_scan,
                dts_scan,
                As_mat,
                Bs_scan,
                Cs_scan,
                Ds_vec,
                z=None,
                delta_bias=dt_bias_vec,
                delta_softplus=True,
                return_last_state=False,
            ).view(B, self.K, -1, L)
        else:
            out_scans = []
            for k_idx in range(self.K):
                start = k_idx * self.d_inner
                end = (k_idx + 1) * self.d_inner
                y_k = selective_scan_ref_pytorch(
                    xs_scan[:, start:end, :],
                    dts_scan[:, start:end, :],
                    As_mat[start:end, :],
                    Bs_scan[:, k_idx, :, :],
                    Cs_scan[:, k_idx, :, :],
                    Ds_vec[start:end],
                    delta_bias=dt_bias_vec[start:end],
                    delta_softplus=True,
                )
                out_scans.append(y_k)
            out_y = torch.stack(out_scans, dim=1)

        # 6. Fold 4 scans back to 2D, normalize, gate by SiLU(z), and project out
        y_merged = self._merge_four_scans(out_y, H, W).to(dtype=z_vis.dtype)
        y_merged = rearrange(y_merged, "b c h w -> b h w c")
        y_vis = self.out_norm_hv(y_merged) * F.silu(z_vis)
        out_vis = self.out_proj_hv(y_vis)
        return rearrange(out_vis, 'b h w c -> b c h w')


class IG_Mamba(nn.Module):
    """
    Illumination-Guided Mamba Block (LayerNorm + IG_Attention + GDFN + Dual Residuals).
    """

    def __init__(
        self,
        dim: int = None,
        d_model: int = None,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        LayerNorm_type: str = 'BiasFree',
        ffn_expansion_factor: float = 2.0,
        use_delta_mod: bool = True,
        use_c_mod: bool = True,
        **kwargs,
    ):
        super(IG_Mamba, self).__init__()
        if dim is None:
            dim = d_model
        if d_model is None:
            d_model = dim
        self.dim = dim
        self.has_guidance = use_delta_mod or use_c_mod

        self.norm_hv = LayerNorm(dim, LayerNorm_type)
        if self.has_guidance:
            self.norm_i = LayerNorm(dim, LayerNorm_type)
        self.norm_hv_2 = LayerNorm(dim, LayerNorm_type)

        self.attn = IG_Attention(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            use_delta_mod=use_delta_mod,
            use_c_mod=use_c_mod,
            **kwargs,
        )
        self.ffn = FeedForward(dim, ffn_expansion_factor=ffn_expansion_factor)

    def forward(self, x_hv, guide_i=None):
        is_list_input = False
        if guide_i is None and isinstance(x_hv, (list, tuple)):
            is_list_input = True
            guide_i, x_hv = x_hv[0], x_hv[1]

        norm_hv = self.norm_hv(x_hv)
        norm_i = self.norm_i(guide_i) if self.has_guidance else None
        hv = x_hv + self.attn(norm_hv, norm_i)
        hv = hv + self.ffn(self.norm_hv_2(hv))

        if is_list_input:
            return [guide_i, hv]
        return hv


# Backward-compatible aliases
IlluminationGuidedDeltaMamba = IG_Mamba
MMMamba = IG_Mamba
Attention = IG_Attention
