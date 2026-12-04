"""Differential Heterogeneous Scattering (DHS) synthesis, batched on GPU.

Each view of a training pair receives an *independent* realisation of:
  * spatially heterogeneous extinction field beta(x) (log-normal, multi-octave)  -> smoke plumes
  * depth-dependent transmission t = exp(-beta(x) * depth)
  * airlight A with low-frequency illumination variation (lights inside smoke)
  * forward-scatter blur (glow), proportional to optical thickness
  * Poisson-Gaussian sensor noise *before* auto-exposure gain, so low-t images get amplified noise
  * auto-exposure contrast stretch (what real cameras do in smoke)
This makes the same 3-D point appear with different contrast/noise in the two views,
which is what breaks descriptor matching in real smoke.
"""
import math

import torch
import torch.nn.functional as F


def lowfreq_noise(b, h, w, device, grids=(3, 5, 9, 17)):
    n = torch.zeros(b, 1, h, w, device=device)
    for i, g in enumerate(grids):
        z = torch.randn(b, 1, g, max(2, int(round(g * w / h))), device=device)
        n += F.interpolate(z, size=(h, w), mode="bicubic", align_corners=False) / (2 ** i)
    n = n - n.mean((2, 3), keepdim=True)
    return n / (n.std((2, 3), keepdim=True) + 1e-6)


def gaussian_blur(x, sigma):
    """per-sample sigma (B,) blur; sigma<0.3 -> identity."""
    out = x.clone()
    for i, s in enumerate(sigma.tolist()):
        if s < 0.3:
            continue
        r = int(math.ceil(2.5 * s))
        k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
        k = k / k.sum()
        xi = F.pad(x[i:i + 1], (r, r, r, r), mode="replicate")
        xi = F.conv2d(xi, k.view(1, 1, 1, -1))
        out[i:i + 1] = F.conv2d(xi, k.view(1, 1, -1, 1))
    return out


def synth_scattering(J, depth, p_clear=0.15, beta_range=(0.3, 6.0)):
    """J, depth: (B,1,H,W) in [0,1]. Returns I, t, A (B,1,1,1)."""
    b, _, h, w = J.shape
    dev = J.device
    u = lambda lo, hi: torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)
    beta0 = torch.exp(u(math.log(beta_range[0]), math.log(beta_range[1])))
    hetero = u(0.0, 0.8)
    beta = beta0 * torch.exp(hetero * lowfreq_noise(b, h, w, dev) - 0.5 * hetero ** 2)
    dd = u(0.0, 0.3) + u(0.5, 1.5) * depth
    t = torch.exp(-beta * dd)
    clear = torch.rand(b, 1, 1, 1, device=dev) < p_clear
    t = torch.where(clear, torch.ones_like(t), t)
    A = u(0.45, 1.0)
    A_map = (A * (1 + 0.08 * lowfreq_noise(b, h, w, dev, grids=(2, 4)))).clamp(0, 1)
    I = J * t + A_map * (1 - t)
    # forward-scatter glow
    thick = (1 - t.mean((1, 2, 3)))
    sigma = 1.6 * thick * (torch.rand(b, device=dev) < 0.6).float()
    I = gaussian_blur(I, sigma)
    # sensor noise (before gain)
    sr = u(0.002, 0.012)
    ss = u(0.0, 0.0006)
    I = I + torch.sqrt(sr ** 2 + ss * I.clamp(min=0)) * torch.randn_like(I)
    # auto-exposure stretch with random strength
    flat = I.flatten(1)
    lo = flat.quantile(0.01, dim=1).view(b, 1, 1, 1)
    hi = flat.quantile(0.99, dim=1).view(b, 1, 1, 1)
    stretched = (I - lo) / (hi - lo).clamp(min=0.05)
    alpha = u(0.2, 1.0)
    I = alpha * stretched + (1 - alpha) * I
    I = (I.clamp(0, 1) * 255).round() / 255
    # exact per-pixel affine formation model incl. exposure:  I_obs = g * J + o
    gain = alpha / (hi - lo).clamp(min=0.05) + (1 - alpha)
    bias = -alpha * lo / (hi - lo).clamp(min=0.05)
    g = gain * t
    o = gain * A_map * (1 - t) + bias
    return I, t, A, g, o
