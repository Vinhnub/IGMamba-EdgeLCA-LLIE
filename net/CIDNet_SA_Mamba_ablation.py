import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from net.HVI_transform import RGB_HVI
from net.transformer_utils import NormDownsample, NormUpsample
from net.Self_Attention import SelfAttentionBlock
from net.standard_mamba import StandardMamba


class CIDNetSAMambaAblation(nn.Module, PyTorchModelHubMixin):
    """
    Controlled Operator-Allocation Ablation Model (Self-Attention vs. Standard Mamba).

    Unlike Cross-Attention vs. Standard Mamba (where LCA introduces cross-branch interaction
    while Standard Mamba is single-branch), BOTH operators here are strictly single-branch
    (zero cross-branch attention, zero EdgeExtractor, zero IGMamba). This cleanly isolates
    the representational suitability of Transposed Channel Self-Attention (`sa`) vs.
    4-Directional 2D Selective State-Space Scanning (`mamba`) for the Intensity (I) and
    Chrominance (HV) pathways:

      1. `mamba_mamba`: HV = StandardMamba, I = StandardMamba
      2. `sa_sa`:       HV = Self-Attention, I = Self-Attention
      3. `sa_mamba`:    HV = Self-Attention, I = StandardMamba
      4. `mamba_sa`:    HV = StandardMamba, I = Self-Attention  (Asymmetric target)

    Uses the exact bug-free 6-stage U-Net topology (matching Algorithm 1) with automatic
    divisible-by-8 padding and zero dead parameters.
    """

    def __init__(
        self,
        hv_mode: str = 'mamba',
        i_mode: str = 'sa',
        channels=[36, 36, 72, 144],
        heads=[1, 2, 4, 8],
        norm: bool = False,
        d_state: int = 16,
        expand: float = 2.0,
        enable_padding: bool = True,
        **kwargs,
    ):
        super(CIDNetSAMambaAblation, self).__init__()

        hv_mode = hv_mode.lower()
        i_mode = i_mode.lower()
        if hv_mode not in ('mamba', 'sa'):
            raise ValueError(f"Invalid hv_mode='{hv_mode}'. Expected 'mamba' or 'sa'.")
        if i_mode not in ('mamba', 'sa'):
            raise ValueError(f"Invalid i_mode='{i_mode}'. Expected 'mamba' or 'sa'.")

        self.hv_mode = hv_mode
        self.i_mode = i_mode
        self.enable_padding = enable_padding

        ch1, ch2, ch3, ch4 = channels
        _, head2, head3, head4 = heads

        # 1. Chrominance branch (HV_ways)
        self.HVE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, kernel_size=3, stride=1, padding=0, bias=False),
        )
        self.HVE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.HVE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.HVE_block3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.HVD_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.HVD_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.HVD_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.HVD_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, kernel_size=3, stride=1, padding=0, bias=False),
        )

        # 2. Intensity branch (I_ways)
        self.IE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(1, ch1, kernel_size=3, stride=1, padding=0, bias=False),
        )
        self.IE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.IE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.IE_block3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.ID_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.ID_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.ID_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.ID_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, kernel_size=3, stride=1, padding=0, bias=False),
        )

        # 3. Six stage operators (purely single-branch per stream)
        stage_configs = [
            (ch2, head2),  # Stage 1 (Encoder 1/2)
            (ch3, head3),  # Stage 2 (Encoder 1/4)
            (ch4, head4),  # Stage 3 (Bottleneck Encoder 1/8)
            (ch4, head4),  # Stage 4 (Bottleneck Decoder 1/8)
            (ch3, head3),  # Stage 5 (Decoder 1/4)
            (ch2, head2),  # Stage 6 (Decoder 1/2)
        ]

        self.I_blocks = nn.ModuleList()
        self.HV_blocks = nn.ModuleList()

        for idx, (dim, num_heads) in enumerate(stage_configs, start=1):
            i_block = self._build_operator(self.i_mode, dim, num_heads, d_state, expand)
            hv_block = self._build_operator(self.hv_mode, dim, num_heads, d_state, expand)
            self.I_blocks.append(i_block)
            self.HV_blocks.append(hv_block)
            setattr(self, f'I_block{idx}', i_block)
            setattr(self, f'HV_block{idx}', hv_block)

        self.trans = RGB_HVI()

    @staticmethod
    def _build_operator(mode: str, dim: int, num_heads: int, d_state: int, expand: float) -> nn.Module:
        if mode == 'mamba':
            return StandardMamba(dim=dim, d_state=d_state, expand=expand)
        return SelfAttentionBlock(dim=dim, num_heads=num_heads)

    def _pad_input(self, x: torch.Tensor, factor: int = 8):
        orig_h, orig_w = x.shape[2], x.shape[3]
        if not self.enable_padding:
            return x, orig_h, orig_w, 0, 0
        pad_h = (factor - orig_h % factor) % factor
        pad_w = (factor - orig_w % factor) % factor
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return x, orig_h, orig_w, pad_h, pad_w

    def forward(self, x: torch.Tensor, return_feats: bool = False):
        x, orig_h, orig_w, pad_h, pad_w = self._pad_input(x, factor=8)
        dtypes = x.dtype

        hvi = self.trans.HVIT(x)
        i = hvi[:, 2:3, :, :].to(dtypes)

        # Shallow features
        i_jump0 = self.IE_block0(i)
        hv_jump0 = self.HVE_block0(hvi)
        i_enc1 = self.IE_block1(i_jump0)
        hv_enc1 = self.HVE_block1(hv_jump0)

        # Encoder (Stages 1 -> 3)
        i_s1 = self.I_block1(i_enc1)
        hv_s1 = self.HV_block1(hv_enc1)
        i_enc2 = self.IE_block2(i_s1)
        hv_enc2 = self.HVE_block2(hv_s1)

        i_s2 = self.I_block2(i_enc2)
        hv_s2 = self.HV_block2(hv_enc2)
        i_enc3 = self.IE_block3(i_s2)
        hv_enc3 = self.HVE_block3(hv_s2)

        i_s3 = self.I_block3(i_enc3)
        hv_s3 = self.HV_block3(hv_enc3)

        # Decoder (Stages 4 -> 6)
        i_s4 = self.I_block4(i_s3)
        hv_s4 = self.HV_block4(hv_s3)

        i_dec3 = self.ID_block3(i_s4, i_s2)
        hv_dec3 = self.HVD_block3(hv_s4, hv_s2)
        i_s5 = self.I_block5(i_dec3)
        hv_s5 = self.HV_block5(hv_dec3)

        i_dec2 = self.ID_block2(i_s5, i_s1)
        hv_dec2 = self.HVD_block2(hv_s5, hv_s1)
        i_s6 = self.I_block6(i_dec2)
        hv_s6 = self.HV_block6(hv_dec2)

        # Reconstruction
        i_res = self.ID_block0(self.ID_block1(i_s6, i_jump0))
        hv_res = self.HVD_block0(self.HVD_block1(hv_s6, hv_jump0))

        output_hvi = torch.cat([hv_res, i_res], dim=1) + hvi
        output_rgb = self.trans.PHVIT(output_hvi)

        if pad_h > 0 or pad_w > 0:
            output_rgb = output_rgb[:, :, :orig_h, :orig_w]

        if return_feats:
            return output_rgb, {
                'i_s1': i_s1, 'hv_s1': hv_s1,
                'i_s2': i_s2, 'hv_s2': hv_s2,
                'i_s3': i_s3, 'hv_s3': hv_s3,
                'i_s4': i_s4, 'hv_s4': hv_s4,
                'i_s5': i_s5, 'hv_s5': hv_s5,
                'i_s6': i_s6, 'hv_s6': hv_s6,
            }
        return output_rgb

    def HVIT(self, x: torch.Tensor) -> torch.Tensor:
        return self.trans.HVIT(x)

    def RGB2YCrCb(self, x: torch.Tensor) -> torch.Tensor:
        return self.trans.RGB2YCrCb(x)


# =============================================================================
# Explicit Subclasses for the 4 Controlled Operator-Allocation Variants
# =============================================================================

class CIDNet_HV_Mamba_I_Mamba(CIDNetSAMambaAblation):
    """Case 1: Color (HV) = Standard Mamba, Intensity (I) = Standard Mamba."""

    def __init__(self, **kwargs):
        super().__init__(hv_mode='mamba', i_mode='mamba', **kwargs)


class CIDNet_HV_SA_I_SA(CIDNetSAMambaAblation):
    """Case 2: Color (HV) = Self-Attention, Intensity (I) = Self-Attention."""

    def __init__(self, **kwargs):
        super().__init__(hv_mode='sa', i_mode='sa', **kwargs)


class CIDNet_HV_SA_I_Mamba(CIDNetSAMambaAblation):
    """Case 3: Color (HV) = Self-Attention, Intensity (I) = Standard Mamba."""

    def __init__(self, **kwargs):
        super().__init__(hv_mode='sa', i_mode='mamba', **kwargs)


class CIDNet_HV_Mamba_I_SA(CIDNetSAMambaAblation):
    """Case 4: Color (HV) = Standard Mamba, Intensity (I) = Self-Attention (Asymmetric)."""

    def __init__(self, **kwargs):
        super().__init__(hv_mode='mamba', i_mode='sa', **kwargs)


SA_MAMBA_ABLATION_CONFIGS = {
    'mamba_mamba': {
        'case_id': 1,
        'hv_mode': 'mamba',
        'i_mode': 'mamba',
        'cls': CIDNet_HV_Mamba_I_Mamba,
        'desc': 'HV: Standard Mamba | I: Standard Mamba (No Cross-Attention)',
    },
    'sa_sa': {
        'case_id': 2,
        'hv_mode': 'sa',
        'i_mode': 'sa',
        'cls': CIDNet_HV_SA_I_SA,
        'desc': 'HV: Self-Attention | I: Self-Attention (No Cross-Attention)',
    },
    'sa_mamba': {
        'case_id': 3,
        'hv_mode': 'sa',
        'i_mode': 'mamba',
        'cls': CIDNet_HV_SA_I_Mamba,
        'desc': 'HV: Self-Attention | I: Standard Mamba (No Cross-Attention)',
    },
    'mamba_sa': {
        'case_id': 4,
        'hv_mode': 'mamba',
        'i_mode': 'sa',
        'cls': CIDNet_HV_Mamba_I_SA,
        'desc': 'HV: Standard Mamba | I: Self-Attention (No Cross-Attention)',
    },
}


def build_sa_mamba_ablation(case_identifier, **kwargs) -> CIDNetSAMambaAblation:
    """
    Factory builder for the 4 controlled Self-Attention vs. Standard Mamba variants.

    Accepts:
        1 / '1' / 'mamba_mamba' / 'both_mamba'
        2 / '2' / 'sa_sa'       / 'both_sa'
        3 / '3' / 'sa_mamba'    / 'hv_sa_i_mamba'
        4 / '4' / 'mamba_sa'    / 'hv_mamba_i_sa'
    """
    alias_map = {
        1: 'mamba_mamba', '1': 'mamba_mamba', 'mamba_mamba': 'mamba_mamba', 'both_mamba': 'mamba_mamba',
        2: 'sa_sa', '2': 'sa_sa', 'sa_sa': 'sa_sa', 'both_sa': 'sa_sa',
        3: 'sa_mamba', '3': 'sa_mamba', 'sa_mamba': 'sa_mamba', 'hv_sa_i_mamba': 'sa_mamba',
        4: 'mamba_sa', '4': 'mamba_sa', 'mamba_sa': 'mamba_sa', 'hv_mamba_i_sa': 'mamba_sa',
    }
    key = alias_map.get(str(case_identifier).lower() if isinstance(case_identifier, str) else case_identifier)
    if key is None:
        raise ValueError(
            f"Unsupported case_identifier='{case_identifier}'. "
            f"Choose one of: {list(SA_MAMBA_ABLATION_CONFIGS.keys())}."
        )
    return SA_MAMBA_ABLATION_CONFIGS[key]['cls'](**kwargs)
