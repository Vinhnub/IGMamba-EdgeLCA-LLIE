import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from net.transformer_utils import LayerNorm
from net.LCA import IEL


class EdgeGuided_CAB(nn.Module):
    """
    Edge-Guided Cross-Attention Block (EdgeGuided_CAB).

    - x (Query):       Intensity stream features (I) [B, C, H, W]
    - y (Key, Value):  Chrominance stream features (HV) [B, C, H, W]
    - edge_map:        Structural edge probability map [B, 1, H_orig, W_orig]

    Key fixes for mathematical soundness:
    1. Structure-preserving downsampling via `adaptive_max_pool2d` so thin structural
       contours are not washed out at deeper scales (1/4, 1/8).
    2. Edge-weighted cosine cross-attention along channels: Q and K are modulated by
       W_e = 1 + edge_scale * E^l prior to spatial L2 normalization.
    3. Biased spatial edge gate (`bias=True`) at output so the sigmoid gate can genuinely
       suppress flat dark background regions toward 0 instead of being pinned at 0.5.
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(EdgeGuided_CAB, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # Query projection (Intensity stream)
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias
        )

        # Key & Value projection (Chrominance stream)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(
            dim * 2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias
        )

        # Stage-specific learnable edge modulation scale (alpha_e)
        self.edge_scale = nn.Parameter(torch.tensor(0.5))

        # Output spatial edge gate (bias=True is essential so flat regions E->0 can close < 0.5)
        self.edge_gate = nn.Sequential(
            nn.Conv2d(1, dim, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    @staticmethod
    def _align_edge_map(edge_map: torch.Tensor, h: int, w: int) -> torch.Tensor:
        eh, ew = edge_map.shape[-2:]
        if (eh, ew) == (h, w):
            return edge_map
        if eh >= h and ew >= w:
            # Max-pooling preserves thin 1-pixel structural contours across scales
            return F.adaptive_max_pool2d(edge_map, output_size=(h, w))
        return F.interpolate(edge_map, size=(h, w), mode='bilinear', align_corners=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor, edge_map: torch.Tensor = None) -> torch.Tensor:
        _, _, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        k, v = self.kv_dwconv(self.kv(y)).chunk(2, dim=1)

        edge_scaled = None
        if edge_map is not None:
            edge_scaled = self._align_edge_map(edge_map, h, w)
            weight = 1.0 + self.edge_scale * edge_scaled
            q = q * weight
            k = k * weight

        # Transposed channel-wise cross-attention (weighted cosine similarity)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = F.softmax((q @ k.transpose(-2, -1)) * self.temperature, dim=-1)
        out = attn @ v

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)

        # Output spatial edge gating
        if edge_scaled is not None:
            gate = self.edge_gate(edge_scaled)
            out = out * gate

        return out


class Edge_Guided_I_LCA(nn.Module):
    """
    Edge-Guided Lighten Cross-Attention (EdgeLCA) for the Intensity stream.

    Uses dedicated LayerNorm layers for the Intensity query (`norm_i`), Chrominance
    key/value (`norm_hv`), and post-attention feed-forward (`norm_ffn`) rather than
    sharing one affine normalization across distinct feature distributions.
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(Edge_Guided_I_LCA, self).__init__()
        self.norm_i = LayerNorm(dim)
        self.norm_hv = LayerNorm(dim)
        self.norm_ffn = LayerNorm(dim)
        self.ffn = EdgeGuided_CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor, edge_map: torch.Tensor = None) -> torch.Tensor:
        x = x + self.ffn(self.norm_i(x), self.norm_hv(y), edge_map=edge_map)
        x = x + self.gdfn(self.norm_ffn(x))
        return x


# Backward-compatible alias
I_LCA_Edge = Edge_Guided_I_LCA
