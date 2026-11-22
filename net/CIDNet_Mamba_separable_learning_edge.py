import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from net.HVI_transform import RGB_HVI
from net.transformer_utils import NormDownsample, NormUpsample
from net.Edge_LCA import Edge_Guided_I_LCA
from net.IG_Mamba import IG_Mamba
from net.edge_filter import EdgeExtractor


class CIDNet(nn.Module, PyTorchModelHubMixin):
    """
    IGELNet: Asymmetric Dual-Branch Low-Light Image Enhancement Network in HVI Space.

    - Intensity (I) branch:   Edge-Guided Lighten Cross-Attention (EdgeLCA) anchored by a
                              Log-Domain Isotropic Structural Edge Extractor.
    - Chrominance (HV) branch: Illumination-Guided Mamba (IGMamba) with K=4 direction-specific
                              modulation of SSM step size (Delta) and readout query (C).

    Architecture fixes over legacy CIDNet backbone:
    - Fixes all 3 U-Net wiring bugs (Encoder Stage 2 -> Bottleneck on both branches, and
      Decoder Stage 2 `I_LCA5` -> `ID_block2`), matching Algorithm 1 strictly.
    - Automatically pads arbitrary input resolutions to multiples of 8 and crops back at output.
    - Eliminates dead parameters and variable shadowing in `return_feats`.
    """

    def __init__(
        self,
        channels=[36, 36, 72, 144],
        heads=[1, 2, 4, 8],
        norm: bool = False,
        use_delta_mod: bool = True,
        use_c_mod: bool = True,
        enable_padding: bool = True,
        **kwargs,
    ):
        super(CIDNet, self).__init__()
        self.enable_padding = enable_padding
        ch1, ch2, ch3, ch4 = channels
        _, head2, head3, head4 = heads

        # 1. Log-domain isotropic structural edge extractor (on single-channel Intensity I)
        self.edge_extractor = EdgeExtractor(in_channels=1, use_blur=True, use_log=True)

        # 2. Chrominance branch (HV_ways)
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

        # 3. Intensity branch (I_ways)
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

        # 4. Edge-Guided Lighten Cross-Attention blocks (Stages 1-6)
        self.I_LCA1 = Edge_Guided_I_LCA(ch2, head2)
        self.I_LCA2 = Edge_Guided_I_LCA(ch3, head3)
        self.I_LCA3 = Edge_Guided_I_LCA(ch4, head4)
        self.I_LCA4 = Edge_Guided_I_LCA(ch4, head4)
        self.I_LCA5 = Edge_Guided_I_LCA(ch3, head3)
        self.I_LCA6 = Edge_Guided_I_LCA(ch2, head2)

        # 5. Illumination-Guided Mamba blocks (Stages 1-6)
        mamba_kwargs = dict(use_delta_mod=use_delta_mod, use_c_mod=use_c_mod)
        self.IG_Mamba_1 = IG_Mamba(ch2, **mamba_kwargs)
        self.IG_Mamba_2 = IG_Mamba(ch3, **mamba_kwargs)
        self.IG_Mamba_3 = IG_Mamba(ch4, **mamba_kwargs)
        self.IG_Mamba_4 = IG_Mamba(ch4, **mamba_kwargs)
        self.IG_Mamba_5 = IG_Mamba(ch3, **mamba_kwargs)
        self.IG_Mamba_6 = IG_Mamba(ch2, **mamba_kwargs)

        self.trans = RGB_HVI()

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

        # Forward HVI transform & structural edge prior extraction
        hvi = self.trans.HVIT(x)
        i = hvi[:, 2:3, :, :].to(dtypes)
        edge_map = self.edge_extractor(i).to(dtypes)

        # Shallow features at full resolution (1/1) and first downsample (1/2)
        i_jump0 = self.IE_block0(i)
        hv_jump0 = self.HVE_block0(hvi)
        i_enc1 = self.IE_block1(i_jump0)
        hv_enc1 = self.HVE_block1(hv_jump0)

        # -----------------------------------------------------------------
        # ENCODER (Stages 1 -> 3)
        # -----------------------------------------------------------------
        # Stage 1 (Scale 1/2)
        i_s1 = self.I_LCA1(i_enc1, hv_enc1, edge_map=edge_map)
        hv_s1 = self.IG_Mamba_1(hv_enc1, i_s1)
        i_enc2 = self.IE_block2(i_s1)
        hv_enc2 = self.HVE_block2(hv_s1)

        # Stage 2 (Scale 1/4) -> refined outputs feed BOTH skip and Bottleneck
        i_s2 = self.I_LCA2(i_enc2, hv_enc2, edge_map=edge_map)
        hv_s2 = self.IG_Mamba_2(hv_enc2, i_s2)
        i_enc3 = self.IE_block3(i_s2)
        hv_enc3 = self.HVE_block3(hv_s2)

        # Stage 3 - Bottleneck Encoder (Scale 1/8)
        i_s3 = self.I_LCA3(i_enc3, hv_enc3, edge_map=edge_map)
        hv_s3 = self.IG_Mamba_3(hv_enc3, i_s3)

        # -----------------------------------------------------------------
        # DECODER (Stages 4 -> 6)
        # -----------------------------------------------------------------
        # Stage 4 - Bottleneck Decoder (Scale 1/8)
        i_s4 = self.I_LCA4(i_s3, hv_s3, edge_map=edge_map)
        hv_s4 = self.IG_Mamba_4(hv_s3, i_s4)

        # Stage 5 (Scale 1/4) -> refined outputs feed Stage 6 Upsample properly
        i_dec3 = self.ID_block3(i_s4, i_s2)
        hv_dec3 = self.HVD_block3(hv_s4, hv_s2)
        i_s5 = self.I_LCA5(i_dec3, hv_dec3, edge_map=edge_map)
        hv_s5 = self.IG_Mamba_5(hv_dec3, i_s5)

        # Stage 6 (Scale 1/2)
        i_dec2 = self.ID_block2(i_s5, i_s1)
        hv_dec2 = self.HVD_block2(hv_s5, hv_s1)
        i_s6 = self.I_LCA6(i_dec2, hv_dec2, edge_map=edge_map)
        hv_s6 = self.IG_Mamba_6(hv_dec2, i_s6)

        # -----------------------------------------------------------------
        # RECONSTRUCTION (Scale 1/1)
        # -----------------------------------------------------------------
        i_dec1 = self.ID_block1(i_s6, i_jump0)
        i_res = self.ID_block0(i_dec1)
        hv_dec1 = self.HVD_block1(hv_s6, hv_jump0)
        hv_res = self.HVD_block0(hv_dec1)

        output_hvi = torch.cat([hv_res, i_res], dim=1) + hvi
        output_rgb = self.trans.PHVIT(output_hvi)

        if pad_h > 0 or pad_w > 0:
            output_rgb = output_rgb[:, :, :orig_h, :orig_w]

        if return_feats:
            feats = {
                'edge_map': edge_map[:, :, :orig_h, :orig_w],
                'i_s1': i_s1,
                'hv_s1': hv_s1,
                'i_s2': i_s2,
                'hv_s2': hv_s2,
                'i_s3': i_s3,
                'hv_s3': hv_s3,
                'i_s4': i_s4,
                'hv_s4': hv_s4,
                'i_s5': i_s5,
                'hv_s5': hv_s5,
                'i_s6': i_s6,
                'hv_s6': hv_s6,
            }
            return output_rgb, feats

        return output_rgb

    def HVIT(self, x: torch.Tensor) -> torch.Tensor:
        return self.trans.HVIT(x)

    def RGB2YCrCb(self, x: torch.Tensor) -> torch.Tensor:
        return self.trans.RGB2YCrCb(x)


# Clear semantic alias matching paper name
IGELNet = CIDNet
