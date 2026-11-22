import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeExtractor(nn.Module):
    """
    Log-Domain Isotropic Structural Edge Extractor.

    Designed specifically for raw low-light intensity inputs X_i in [0, 1]:
    1. Gaussian pre-filtering (sigma=1.0, k=3) suppresses isolated sensor noise.
    2. Logarithmic Retinex compression log(X_i^b + log_eps) maps multiplicative
       illumination scaling (I = R * L) into additive shifts, preserving Weber-law
       edge contrast in severely underexposed regions without amplifying 1-bit dark noise.
    3. Isotropic non-negative multi-order magnitudes are computed BEFORE fusion:
       - First-order Sobel magnitude:  M_sobel = sqrt(G_x^2 + G_y^2 + eps)
       - Second-order Laplacian mag:   M_lap   = |G_lap|
       fused via strictly positive convex weights softmax(theta), eliminating the
       directional blind spots and 1st/2nd-order phase cancellation of signed linear fusion.
    4. Outlier-robust per-sample RMS normalization replaces fragile global min-max scaling,
       ensuring consistent distributions across training crops and full-resolution test images.
    5. Learnable affine + Sigmoid maps normalized gradients to a smooth edge probability map
       E in (0, 1) without vanishing gradients in dark regions.
    """

    def __init__(
        self,
        in_channels: int = 1,
        rgb_to_gray: bool = False,
        use_blur: bool = True,
        blur_kernel_size: int = 3,
        blur_sigma: float = 1.0,
        use_log: bool = True,
        log_eps: float = 0.02,
        init_scale: float = 2.0,
        init_offset: float = -2.0,
        **kwargs,
    ):
        super(EdgeExtractor, self).__init__()
        self.in_channels = in_channels
        self.rgb_to_gray = rgb_to_gray and (in_channels == 3)
        self.use_blur = use_blur
        self.blur_kernel_size = blur_kernel_size
        self.use_log = use_log
        self.log_eps = log_eps

        # 1. Fixed Gaussian smoothing pre-filter for sensor grain suppression
        if self.use_blur:
            self.register_buffer(
                'gaussian_kernel',
                self._create_gaussian_kernel(blur_kernel_size, blur_sigma),
            )

        # 2. Fixed differential operators (first-order Sobel X/Y + second-order Laplacian)
        self.register_buffer(
            'sobel_x',
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3),
        )
        self.register_buffer(
            'sobel_y',
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3),
        )
        self.register_buffer(
            'laplacian',
            torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3),
        )

        # 3. Convex non-negative fusion weights for [M_sobel, M_lap] via softmax
        self.fusion_logits = nn.Parameter(torch.zeros(2))

        # 4. Learnable affine mapping parameters for Sigmoid edge probability
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.offset = nn.Parameter(torch.tensor(float(init_offset)))

    @staticmethod
    def _create_gaussian_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        grid_x, grid_y = torch.meshgrid(coords, coords, indexing='ij')
        gaussian = torch.exp(-(grid_x ** 2 + grid_y ** 2) / (2.0 * (sigma ** 2)))
        gaussian = gaussian / gaussian.sum()
        return gaussian.view(1, 1, kernel_size, kernel_size)

    def get_fusion_weights(self) -> torch.Tensor:
        """Return strictly positive convex fusion weights [w_sobel, w_lap]."""
        return F.softmax(self.fusion_logits, dim=0)

    def forward(self, x: torch.Tensor, average_channels: bool = False) -> torch.Tensor:
        _, C, _, _ = x.shape
        if C != self.in_channels:
            raise ValueError(
                f"EdgeExtractor initialized with in_channels={self.in_channels}, got {C}."
            )

        # Step 1: Collapse to single channel if needed
        if C > 1:
            if self.rgb_to_gray:
                weight = torch.tensor(
                    [0.299, 0.587, 0.114], dtype=x.dtype, device=x.device
                ).view(1, C, 1, 1)
                target = (x * weight).sum(dim=1, keepdim=True)
            else:
                target = x.mean(dim=1, keepdim=True)
        else:
            target = x

        # Step 2: Gaussian smoothing pre-filter (with dynamic padding matching kernel size)
        if self.use_blur:
            pad = self.blur_kernel_size // 2
            target = F.conv2d(
                F.pad(target, (pad, pad, pad, pad), mode='replicate'),
                self.gaussian_kernel.to(dtype=target.dtype),
            )

        # Step 3: Log-domain compression for Weber-law illumination invariance
        if self.use_log:
            target = torch.log(torch.clamp(target, min=0.0) + self.log_eps)

        # Step 4: Isotropic non-negative multi-order gradient magnitudes
        padded = F.pad(target, (1, 1, 1, 1), mode='replicate')
        grad_x = F.conv2d(padded, self.sobel_x.to(dtype=target.dtype))
        grad_y = F.conv2d(padded, self.sobel_y.to(dtype=target.dtype))
        grad_lap = F.conv2d(padded, self.laplacian.to(dtype=target.dtype))

        mag_sobel = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-8)
        mag_lap = torch.abs(grad_lap)

        # Convex non-negative fusion (zero directional blind spots, zero phase cancellation)
        w = self.get_fusion_weights().to(dtype=target.dtype)
        gradient_magnitude = w[0] * mag_sobel + w[1] * mag_lap

        # Step 5: Outlier-robust per-sample RMS normalization + Sigmoid probability mapping
        rms = torch.sqrt(gradient_magnitude.pow(2).mean(dim=(2, 3), keepdim=True) + 1e-8)
        gradient_norm = gradient_magnitude / rms

        edge_map = torch.sigmoid(self.scale * gradient_norm + self.offset)
        return edge_map
