import torch
import torch.nn as nn

pi = 3.141592653589793


class RGB_HVI(nn.Module):
    """
    Differentiable RGB <-> HVI (Horizontal/Vertical-Intensity) color space transform.

    Improvements over the raw CIDNet implementation:
    - Eliminates uninitialized memory allocation (`torch.Tensor` -> `torch.zeros_like`).
    - Clamps learnable `density_k` strictly positive (`min=1e-3`) for numerical stability.
    - Uses differentiable `k` directly in both `HVIT` and `PHVIT` instead of caching a
      detached Python float (`self.this_k = k.item()`), keeping gradient flow clean and
      thread/DDP-safe.
    """

    def __init__(self):
        super(RGB_HVI, self).__init__()
        self.density_k = nn.Parameter(torch.full([1], 0.2))  # k is reciprocal to paper notation
        self.gated = False
        self.gated2 = False
        self.alpha = 1.0
        self.alpha_s = 1.3

    def _get_k(self) -> torch.Tensor:
        return torch.clamp(self.density_k, min=1e-3)

    @property
    def this_k(self) -> float:
        """Backward-compatible scalar accessor for logging/inspection."""
        return float(self._get_k().detach().item())

    def HVIT(self, img: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        r, g, b = img[:, 0], img[:, 1], img[:, 2]
        value = img.max(dim=1)[0]
        img_min = img.min(dim=1)[0]
        delta = value - img_min

        # Safe functional hue computation without uninitialized buffers or in-place mutation
        hue = torch.zeros_like(value)
        hue = torch.where(b == value, 4.0 + (r - g) / (delta + eps), hue)
        hue = torch.where(g == value, 2.0 + (b - r) / (delta + eps), hue)
        hue = torch.where(r == value, ((g - b) / (delta + eps)) % 6.0, hue)
        hue = torch.where(delta == 0, torch.zeros_like(hue), hue)
        hue = hue / 6.0

        saturation = torch.where(value == 0, torch.zeros_like(value), delta / (value + eps))

        hue = hue.unsqueeze(1)
        saturation = saturation.unsqueeze(1)
        value = value.unsqueeze(1)

        k = self._get_k()
        color_sensitive = ((value * 0.5 * pi).sin() + eps).pow(k)
        ch = (2.0 * pi * hue).cos()
        cv = (2.0 * pi * hue).sin()
        H = color_sensitive * saturation * ch
        V = color_sensitive * saturation * cv
        I = value
        return torch.cat([H, V, I], dim=1)

    def PHVIT(self, img: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        H, V, I = img[:, 0, :, :], img[:, 1, :, :], img[:, 2, :, :]

        H = torch.clamp(H, -1.0, 1.0)
        V = torch.clamp(V, -1.0, 1.0)
        I = torch.clamp(I, 0.0, 1.0)

        v = I
        k = self._get_k()
        color_sensitive = ((v * 0.5 * pi).sin() + eps).pow(k)
        H = torch.clamp(H / (color_sensitive + eps), -1.0, 1.0)
        V = torch.clamp(V / (color_sensitive + eps), -1.0, 1.0)

        h = (torch.atan2(V + eps, H + eps) / (2.0 * pi)) % 1.0
        s = torch.sqrt(H ** 2 + V ** 2 + eps)

        if self.gated:
            s = s * self.alpha_s

        s = torch.clamp(s, 0.0, 1.0)
        v = torch.clamp(v, 0.0, 1.0)

        r = torch.zeros_like(h)
        g = torch.zeros_like(h)
        b = torch.zeros_like(h)

        hi = torch.floor(h * 6.0)
        f = h * 6.0 - hi
        p = v * (1.0 - s)
        q = v * (1.0 - (f * s))
        t = v * (1.0 - ((1.0 - f) * s))

        hi0 = hi == 0
        hi1 = hi == 1
        hi2 = hi == 2
        hi3 = hi == 3
        hi4 = hi == 4
        hi5 = hi == 5

        r[hi0], g[hi0], b[hi0] = v[hi0], t[hi0], p[hi0]
        r[hi1], g[hi1], b[hi1] = q[hi1], v[hi1], p[hi1]
        r[hi2], g[hi2], b[hi2] = p[hi2], v[hi2], t[hi2]
        r[hi3], g[hi3], b[hi3] = p[hi3], q[hi3], v[hi3]
        r[hi4], g[hi4], b[hi4] = t[hi4], p[hi4], v[hi4]
        r[hi5], g[hi5], b[hi5] = v[hi5], p[hi5], q[hi5]

        rgb = torch.cat([r.unsqueeze(1), g.unsqueeze(1), b.unsqueeze(1)], dim=1)
        if self.gated2:
            rgb = rgb * self.alpha
        return rgb

    def RGB2YCrCb(self, img: torch.Tensor) -> torch.Tensor:
        """Convert RGB [B, 3, H, W] in [0, 1] to YCrCb [B, 3, H, W] (ITU-R BT.601)."""
        r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
        Y = 0.299 * r + 0.587 * g + 0.114 * b
        Cr = (r - Y) * 0.713 + 0.5
        Cb = (b - Y) * 0.564 + 0.5
        return torch.cat(
            [torch.clamp(Y, 0.0, 1.0), torch.clamp(Cr, 0.0, 1.0), torch.clamp(Cb, 0.0, 1.0)],
            dim=1,
        )

    def YCrCb2RGB(self, img: torch.Tensor) -> torch.Tensor:
        """Convert YCrCb [B, 3, H, W] back to RGB [B, 3, H, W] in [0, 1]."""
        Y = img[:, 0:1]
        Cr = img[:, 1:2] - 0.5
        Cb = img[:, 2:3] - 0.5
        r = Y + 1.403 * Cr
        g = Y - 0.714 * Cr - 0.344 * Cb
        b = Y + 1.773 * Cb
        return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)
