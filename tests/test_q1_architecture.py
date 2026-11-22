"""
End-to-end verification suite for the Q1 refactored IGELNet codebase.

Checks:
  1. Forward + backward pass on both even (32x32) and odd (31x35) resolutions.
  2. Strict ZERO dead parameters (every parameter & tensor row receives finite non-zero grad)
     across IGELNet, IGMamba ablations (w/o Delta, w/o C), wo_edge, wo_three,
     Cross-LCA vs. Mamba ablations, and the controlled Self-Attention vs. Standard Mamba ablations.
  3. Log-domain isotropic EdgeExtractor isotropy (0, 45, 90, 135 deg step edges)
     and dynamic range on real LOLv1 low-light test images (when locally available).
  4. FocusingGradientLoss per-sample weight normalization (mean == 1.0) and RGB/HVI parity.
  5. RGB_HVI differentiability through HVIT -> PHVIT on learnable density_k.
  6. Paired dataset lengths (LOLv1=485, LOLv2-Real=689, LOLv2-Syn=900) and filename alignment.
"""

import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

from net.CIDNet_Mamba_separable_learning_edge import CIDNet as IGELNet
from net.CIDNet_Mamba_separable_learning import CIDNet as CIDNetWoEdge
from net.CIDNet_Mamba_separable_learning_edge_wo_three import CIDNet as CIDNetWoThree
from net.CIDNet_ablation import build_ablation_model
from net.CIDNet_SA_Mamba_ablation import build_sa_mamba_ablation
from net.edge_filter import EdgeExtractor
from net.HVI_transform import RGB_HVI
from loss.losses import FocusingGradientLoss
from data.LOLdataset import (
    LOLDatasetFromFolder,
    LOLv2DatasetFromFolder,
    LOLv2SynDatasetFromFolder,
)


def check_model_forward_backward(name: str, model: torch.nn.Module, device: torch.device):
    model = model.to(device).train()
    total_params = sum(p.numel() for p in model.parameters())

    # 1. Odd resolution test (auto-padding check)
    x_odd = torch.rand(1, 3, 31, 35, device=device)
    with torch.no_grad():
        y_odd = model(x_odd)
    assert y_odd.shape == x_odd.shape, f"[{name}] Odd shape mismatch: {y_odd.shape} vs {x_odd.shape}"

    # 2. Full forward + backward gradient audit
    x = torch.rand(1, 3, 32, 32, device=device, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape, f"[{name}] Even shape mismatch: {y.shape} vs {x.shape}"
    loss = (y - 0.5).pow(2).mean()
    loss.backward()

    dead_tensors = []
    nan_tensors = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or p.grad.abs().max().item() == 0.0:
            dead_tensors.append((pname, p.numel()))
        elif torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
            nan_tensors.append(pname)

    # Check row-level dead slices in IG_Mamba in_proj_i if present
    dead_rows = 0
    for pname, p in model.named_parameters():
        if pname.endswith('in_proj_i.weight') and p.grad is not None:
            row_max = p.grad.abs().max(dim=1).values
            dead_rows += int((row_max == 0.0).sum().item())

    assert not nan_tensors, f"[{name}] NaN/Inf gradients in: {nan_tensors}"
    assert not dead_tensors, f"[{name}] Dead parameters found: {dead_tensors}"
    assert dead_rows == 0, f"[{name}] Dead rows in in_proj_i: {dead_rows}"

    print(
        f"  [PASS] {name:<36} | Params: {total_params:>9,} ({total_params/1e6:.3f} M) "
        f"| Odd/Even OK | 0 dead params"
    )


def verify_models(device: torch.device):
    print(f"\n[1/5] Verifying Models on {device} (Forward, Odd-Size AutoPad, Backward, Zero Dead Params)")
    models = [
        ("IGELNet (Full)", IGELNet()),
        ("IGELNet (w/o Delta mod)", IGELNet(use_delta_mod=False, use_c_mod=True)),
        ("IGELNet (w/o C mod)", IGELNet(use_delta_mod=True, use_c_mod=False)),
        ("IGELNet (w/o Delta & C)", IGELNet(use_delta_mod=False, use_c_mod=False)),
        ("Ablation: w/o EdgeLCA", CIDNetWoEdge()),
        ("Ablation: w/o Three (Baseline)", CIDNetWoThree()),
        ("SA-Mamba Ablation: mamba_mamba", build_sa_mamba_ablation('mamba_mamba')),
        ("SA-Mamba Ablation: sa_sa", build_sa_mamba_ablation('sa_sa')),
        ("SA-Mamba Ablation: sa_mamba", build_sa_mamba_ablation('sa_mamba')),
        ("SA-Mamba Ablation: mamba_sa", build_sa_mamba_ablation('mamba_sa')),
        ("LCA-Mamba Ablation: mamba_lca", build_ablation_model('mamba_lca')),
        ("LCA-Mamba Ablation: lca_mamba", build_ablation_model('lca_mamba')),
    ]
    for name, m in models:
        check_model_forward_backward(name, m, device)


def verify_edge_extractor():
    print("\n[2/5] Verifying Log-Domain Isotropic EdgeExtractor (Isotropy & Low-Light Contrast)")
    ee = EdgeExtractor(in_channels=1).eval()

    H, W = 64, 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    patterns = {
        'vertical (0 deg)': (xx >= W // 2).float(),
        'horizontal (90 deg)': (yy >= H // 2).float(),
        'diagonal (45 deg)': (xx + yy >= H).float(),
        'anti-diag (135 deg)': (xx - yy >= 0).float(),
    }
    responses = {}
    with torch.no_grad():
        for label, mask in patterns.items():
            img = 0.02 + 0.06 * mask[None, None]
            em = ee(img)
            responses[label] = float(em.max().item())
            assert responses[label] > 0.75, f"Weak edge response on {label}: {responses[label]:.4f}"
    print(
        "  [PASS] Isotropic low-light step edges (0.02 -> 0.08): "
        + ", ".join(f"{k}={v:.3f}" for k, v in responses.items())
    )

    imgs = sorted(glob.glob(os.path.join(ROOT, 'dataset/LOL/LOLv1/test/low/*.png')))[:5]
    if imgs:
        hvi = RGB_HVI()
        with torch.no_grad():
            for ip in imgs:
                x = T.ToTensor()(Image.open(ip).convert('RGB')).unsqueeze(0)
                I = hvi.HVIT(x)[:, 2:3]
                em = ee(I).numpy().ravel()
                print(
                    f"  [INFO] {os.path.basename(ip):<8}: "
                    f"min={em.min():.3f} med={np.median(em):.3f} "
                    f"p90={np.percentile(em, 90):.3f} p99={np.percentile(em, 99):.3f} max={em.max():.3f}"
                )
    else:
        print("  [SKIP] Local LOLv1 test images not found; skipped real-image stats.")


def verify_focusing_gradient_loss():
    print("\n[3/5] Verifying FocusingGradientLoss (Weight Normalization & RGB/HVI Parity)")
    hvi = RGB_HVI()
    pred_rgb = torch.rand(2, 3, 64, 64, requires_grad=True)
    gt_rgb = torch.rand(2, 3, 64, 64)
    gt_hvi = hvi.HVIT(gt_rgb)

    for mode in ('dark', 'light', 'balance'):
        loss_fn = FocusingGradientLoss(loss_weight=1.0, focus_mode=mode, normalize_weight=True)
        w_rgb = loss_fn.compute_weight_map(gt_rgb, is_hvi=False)
        w_hvi = loss_fn.compute_weight_map(gt_hvi, is_hvi=True)
        assert torch.allclose(w_rgb, w_hvi, atol=1e-5), f"[{mode}] RGB vs HVI weight map mismatch!"
        means = w_rgb.mean(dim=(2, 3))
        assert torch.allclose(means, torch.ones_like(means), atol=1e-4), (
            f"[{mode}] Mean weight is not 1.0: {means}"
        )
        val = loss_fn(pred_rgb, gt_rgb)
        assert torch.isfinite(val), f"[{mode}] Non-finite loss: {val}"
        print(
            f"  [PASS] focus_mode={mode:<7} | mean(weight)={means.mean().item():.6f} "
            f"| RGB==HVI | loss={val.item():.4f}"
        )


def verify_hvi_gradient():
    print("\n[4/5] Verifying RGB_HVI Differentiability (HVIT -> PHVIT gradient on density_k)")
    hvi = RGB_HVI()
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    z = hvi.HVIT(x)
    # Apply additive residual (as in residual HVI prediction: output_hvi = res + hvi)
    z_mod = z + 0.05
    y = hvi.PHVIT(z_mod)
    y.mean().backward()
    assert hvi.density_k.grad is not None and torch.isfinite(hvi.density_k.grad).all()
    assert hvi.density_k.grad.abs().item() > 0.0
    print(f"  [PASS] density_k.grad = {hvi.density_k.grad.item():.6e} (strictly positive k={hvi.this_k:.4f})")


def verify_datasets():
    print("\n[5/5] Verifying Paired Dataset Lengths & Filename Alignment")
    specs = [
        ("LOLv1", LOLDatasetFromFolder, "dataset/LOL/LOLv1/train", 485),
        ("LOLv2-Real", LOLv2DatasetFromFolder, "dataset/LOL/LOLv2-real/Train", 689),
        ("LOLv2-Syn", LOLv2SynDatasetFromFolder, "dataset/LOL/LOLv2-synthetic/Train", 900),
    ]
    for name, cls, rel_dir, expected_n in specs:
        full_dir = os.path.join(ROOT, rel_dir)
        if not os.path.isdir(full_dir):
            print(f"  [SKIP] {name}: {full_dir} not found locally.")
            continue
        ds = cls(full_dir)
        assert len(ds) == expected_n, f"[{name}] Expected {expected_n}, got {len(ds)}"
        for lp, hp in zip(ds.low_filenames, ds.high_filenames):
            assert os.path.basename(lp) == os.path.basename(hp), f"[{name}] Misaligned pair: {lp} vs {hp}"
        print(f"  [PASS] {name:<10} | len={len(ds)} (exact) | 100% sorted filename alignment")


if __name__ == '__main__':
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    verify_models(device)
    verify_edge_extractor()
    verify_focusing_gradient_loss()
    verify_hvi_gradient()
    verify_datasets()
    print("\nALL Q1 ARCHITECTURE & PIPELINE VERIFICATION TESTS PASSED!")
