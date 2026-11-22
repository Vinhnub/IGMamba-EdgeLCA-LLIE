import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from net.HVI_transform import RGB_HVI
from net.transformer_utils import NormDownsample, NormUpsample
from net.LCA import I_LCA
from net.standard_mamba import StandardMamba


class CIDNet(nn.Module, PyTorchModelHubMixin):
    """
    Asymmetric Baseline (w/o EdgeLCA, w/o IGMamba): Standard I_LCA (I) + StandardMamba (HV).

    Fixes the Stage 2 and Stage 5 wiring bugs so `I_LCA5` is properly connected to `ID_block2`
    (previously 100% dead / zero gradient in this variant).
    """

    def __init__(
        self,
        channels=[36, 36, 72, 144],
        heads=[1, 2, 4, 8],
        norm: bool = False,
        enable_padding: bool = True,
        **kwargs,
    ):
        super(CIDNet, self).__init__()
        self.enable_padding = enable_padding
        ch1, ch2, ch3, ch4 = channels
        _, head2, head3, head4 = heads

        # Chrominance branch (HV_ways)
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

        # Intensity branch (I_ways)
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

        # Standard I_LCA
        self.I_LCA1 = I_LCA(ch2, head2)
        self.I_LCA2 = I_LCA(ch3, head3)
        self.I_LCA3 = I_LCA(ch4, head4)
        self.I_LCA4 = I_LCA(ch4, head4)
        self.I_LCA5 = I_LCA(ch3, head3)
        self.I_LCA6 = I_LCA(ch2, head2)

        # Standard 2D Mamba
        self.StandardMamba_1 = StandardMamba(ch2)
        self.StandardMamba_2 = StandardMamba(ch3)
        self.StandardMamba_3 = StandardMamba(ch4)
        self.StandardMamba_4 = StandardMamba(ch4)
        self.StandardMamba_5 = StandardMamba(ch3)
        self.StandardMamba_6 = StandardMamba(ch2)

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

        hvi = self.trans.HVIT(x)
        i = hvi[:, 2:3, :, :].to(dtypes)

        i_jump0 = self.IE_block0(i)
        hv_jump0 = self.HVE_block0(hvi)
        i_enc1 = self.IE_block1(i_jump0)
        hv_enc1 = self.HVE_block1(hv_jump0)

        # Encoder
        i_s1 = self.I_LCA1(i_enc1, hv_enc1)
        hv_s1 = self.StandardMamba_1(hv_enc1)
        i_enc2 = self.IE_block2(i_s1)
        hv_enc2 = self.HVE_block2(hv_s1)

        i_s2 = self.I_LCA2(i_enc2, hv_enc2)
        hv_s2 = self.StandardMamba_2(hv_enc2)
        i_enc3 = self.IE_block3(i_s2)
        hv_enc3 = self.HVE_block3(hv_s2)

        i_s3 = self.I_LCA3(i_enc3, hv_enc3)
        hv_s3 = self.StandardMamba_3(hv_enc3)

        # Decoder
        i_s4 = self.I_LCA4(i_s3, hv_s3)
        hv_s4 = self.StandardMamba_4(hv_s3)

        i_dec3 = self.ID_block3(i_s4, i_s2)
        hv_dec3 = self.HVD_block3(hv_s4, hv_s2)
        i_s5 = self.I_LCA5(i_dec3, hv_dec3)
        hv_s5 = self.StandardMamba_5(hv_dec3)

        i_dec2 = self.ID_block2(i_s5, i_s1)
        hv_dec2 = self.HVD_block2(hv_s5, hv_s1)
        i_s6 = self.I_LCA6(i_dec2, hv_dec2)
        hv_s6 = self.StandardMamba_6(hv_dec2)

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
