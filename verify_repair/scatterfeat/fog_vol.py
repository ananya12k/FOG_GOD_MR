"""Volumetric heterogeneous scattering with active illumination (VHS), batched on GPU.

Improves on the screen-space DHS model (fog.py) by rendering the participating medium along each camera ray:
  * relative depth (Depth-Anything-V2) is mapped to a random metric range; the ray is split into K depth slabs;
  * every slab has its own log-normal, multi-octave density field beta_k(x) (plumes at different depths, so near
    smoke occludes far smoke) and a vertical gradient (smoke accumulates under the ceiling);
  * emission-absorption volume rendering:  I = J * T(z) + sum_k L_k(x) * (1 - exp(-beta_k dz_k)) * T_k,
    where T_k is the transmittance from the camera to slab k;
  * in-scattered light L_k = ambient airlight (slowly varying) + ACTIVE backscatter from a light source mounted at
    the camera (robots carry their own lights): a beam around the optical axis whose irradiance falls off as
    1/z^2, which produces the bright veil seen in real smoke;
  * forward-scatter glow, Poisson-Gaussian sensor noise before gain, auto-exposure stretch (as in fog.py).
"""
import math
import torch
from fog import gaussian_blur, lowfreq_noise


def synth_volumetric(J, depth, K=8, p_light=0.5, beta=None, light=None, sensor=True, seed_fields=None):
    b, _, h, w = J.shape; dev = J.device
    u = lambda lo, hi: torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)
    zmax = u(4.0, 25.0)
    z = 0.3 + depth.clamp(0, 1) * zmax                                            # metric-like depth per pixel
    beta0 = torch.exp(u(math.log(0.02), math.log(0.6))) if beta is None else torch.full((b, 1, 1, 1), float(beta), device=dev)
    hetero = u(0.2, 1.0)
    yy = torch.linspace(1, 0, h, device=dev).view(1, 1, h, 1)
    vgrad = torch.exp(u(-0.3, 1.0) * (yy - 0.5))                                  # denser near the top
    A = u(0.35, 0.95)
    L0 = u(0.3, 1.6) * (torch.rand(b, 1, 1, 1, device=dev) < p_light).float() if light is None else torch.full((b, 1, 1, 1), float(light), device=dev)
    sig = u(0.25, 0.6)
    xs = torch.linspace(-1, 1, w, device=dev).view(1, 1, 1, w); ys = torch.linspace(-h / w, h / w, h, device=dev).view(1, 1, h, 1)
    cx, cy = u(-0.15, 0.15), u(-0.1, 0.2)
    beam = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sig ** 2))
    edges = 0.3 + zmax * (torch.logspace(0, 1, K + 1, device=dev).view(1, K + 1, 1, 1) - 1) / 9   # geometric slabs
    T = torch.ones_like(J); I_in = torch.zeros_like(J)
    for k in range(K):
        z0, z1 = edges[:, k:k + 1], edges[:, k + 1:k + 2]
        dz = (torch.minimum(z, z1) - z0).clamp(min=0)                             # ray length inside slab k
        bk = beta0 * vgrad * torch.exp(hetero * lowfreq_noise(b, h, w, dev) - 0.5 * hetero ** 2)
        zc = 0.5 * (z0 + z1)
        Lk = (A * (1 + 0.08 * lowfreq_noise(b, h, w, dev, grids=(2, 4)))) + L0 * beam / (1 + zc ** 2 / 4)
        a_k = 1 - torch.exp(-bk * dz)
        I_in = I_in + T * a_k * Lk
        T = T * (1 - a_k)
    I = J * T + I_in
    if not sensor:
        return I.clamp(0, 1), T
    thick = (1 - T.mean((1, 2, 3)))
    I = gaussian_blur(I, 1.8 * thick * (torch.rand(b, device=dev) < 0.6).float())
    sr, ss = u(0.002, 0.012), u(0.0, 0.0006)
    I = I + torch.sqrt(sr ** 2 + ss * I.clamp(min=0)) * torch.randn_like(I)
    flat = I.flatten(1); lo = flat.quantile(0.01, dim=1).view(b, 1, 1, 1); hi = flat.quantile(0.99, dim=1).view(b, 1, 1, 1)
    alpha = u(0.2, 1.0)
    I = alpha * (I - lo) / (hi - lo).clamp(min=0.05) + (1 - alpha) * I
    return (I.clamp(0, 1) * 255).round() / 255, T
