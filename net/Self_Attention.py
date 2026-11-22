import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from net.transformer_utils import LayerNorm
from net.LCA import IEL


class SAB(nn.Module):
    """
    Self-Attention Block (Multi-Dconv Head Transposed Self-Attention).

    Matches CAB (Cross-Attention Block) 1:1 in channel count and computational footprint,
    except Q, K, and V are all projected from the same single-branch feature map x
    (zero cross-branch interaction).
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(SAB, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _, _, h, w = x.shape

        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = F.softmax((q @ k.transpose(-2, -1)) * self.temperature, dim=-1)
        out = attn @ v

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class SelfAttentionBlock(nn.Module):
    """
    Single-branch Transposed Self-Attention block with IEL FFN and dual residuals.

    Designed for controlled operator-allocation ablations against StandardMamba:
    both operators are strictly single-branch (no cross-branch leakage), isolating
    the representational effect of channel self-attention vs. 2D selective scanning.
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(SelfAttentionBlock, self).__init__()
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)
        self.attn = SAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.gdfn(self.norm2(x))
        return x


# Backward-compatible aliases
I_SA = SelfAttentionBlock
LSA = SelfAttentionBlock
