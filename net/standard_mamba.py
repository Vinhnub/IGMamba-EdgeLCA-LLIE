import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from net.IG_Mamba import (
    HAS_MAMBA_CUDA,
    LayerNorm,
    FeedForward,
    selective_scan_ref_pytorch,
)

if HAS_MAMBA_CUDA:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


class StandardMambaAttention(nn.Module):
    """
    Standard 2D Mamba Attention (4-directional selective scan, single-branch, no IG guidance).

    Mirrors `IG_Attention` 1:1 without the illumination guidance pathway, and removes
    unnecessary `window_size=2` padding since 4-way scanning natively supports arbitrary (H, W).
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

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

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

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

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
        B, C, H, W = x.shape
        L = H * W
        scan1 = x.reshape(B, C, L)
        scan2 = x.flip(-1).flip(-2).reshape(B, C, L)
        scan3 = x.transpose(-1, -2).contiguous().reshape(B, C, L)
        scan4 = x.transpose(-1, -2).flip(-1).flip(-2).contiguous().reshape(B, C, L)
        return torch.stack([scan1, scan2, scan3, scan4], dim=1)

    @staticmethod
    def _merge_four_scans(y_scans: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, _, C, _ = y_scans.shape
        y1 = y_scans[:, 0].reshape(B, C, H, W)
        y2 = y_scans[:, 1].reshape(B, C, H, W).flip(-1).flip(-2)
        y3 = y_scans[:, 2].reshape(B, C, W, H).transpose(-1, -2)
        y4 = y_scans[:, 3].reshape(B, C, W, H).flip(-1).flip(-2).transpose(-1, -2)
        return y1 + y2 + y3 + y4

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        B, _, H, W = x.shape
        L = H * W

        x_proj = rearrange(x, 'b c h w -> b h w c')
        x_feat, z = self.in_proj(x_proj).chunk(2, dim=-1)
        x_feat = self.act(self.conv2d(x_feat.permute(0, 3, 1, 2).contiguous()))

        xs = self._get_four_scans(x_feat)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs_scan = xs.float().contiguous().view(B, -1, L)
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

        y_merged = self._merge_four_scans(out_y, H, W).to(dtype=z.dtype)
        y_merged = rearrange(y_merged, "b c h w -> b h w c")
        y_out = self.out_norm(y_merged) * F.silu(z)
        out = self.out_proj(y_out)
        return rearrange(out, 'b h w c -> b c h w')


class StandardMamba(nn.Module):
    """Standard 2D Mamba Block (LayerNorm + StandardMambaAttention + GDFN + Dual Residuals)."""

    def __init__(
        self,
        dim: int = None,
        d_model: int = None,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        LayerNorm_type: str = 'BiasFree',
        ffn_expansion_factor: float = 2.0,
        **kwargs,
    ):
        super(StandardMamba, self).__init__()
        if dim is None:
            dim = d_model
        if d_model is None:
            d_model = dim
        self.dim = dim

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.attn = StandardMambaAttention(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            **kwargs,
        )
        self.ffn = FeedForward(dim, ffn_expansion_factor=ffn_expansion_factor)

    def forward(self, x, guide=None):
        if guide is None and isinstance(x, (list, tuple)):
            x = x[0]
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


VanillaMamba = StandardMamba
Mamba2D = StandardMamba
VMambaBlock = StandardMamba
