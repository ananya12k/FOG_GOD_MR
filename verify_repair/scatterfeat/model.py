"""ScatterPoint: a physics-structured, scattering-robust keypoint detector/descriptor.

Image formation in fog / smoke (Koschmieder):   I = J * t + A * (1 - t),  t = exp(-beta * d)
followed by camera auto-exposure (contrast stretch) and sensor noise.

The student keeps SuperPoint's descriptor space (so a pretrained LightGlue and
SuperPoint-based SLAM such as Rover-SLAM can use it unchanged) and adds:
  (1) ScatterStem   - predicts transmission t^ and the per-pixel scattering+exposure model
                      I_obs = g*J + o (g = exposure gain*t, o = gain*A*(1-t) + exposure offset)
                      and inverts it: J^ = (I - o^) / g^ ;
                      the encoder sees [I, J^, t^]. New input channels are zero-initialised,
                      so at step 0 the student == SuperPoint.
  (2) TransFiLM     - transmission-conditioned FiLM on the shared encoder output feeding
                      both heads (zero-initialised).
  (3) Reliability   - per-cell probability that the descriptor will be matched correctly
                      under scattering; final keypoint score = detector prob * reliability.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightglue.superpoint import SuperPoint, simple_nms, sample_descriptors, top_k_keypoints


def load_superpoint_from_onnx(sp: SuperPoint, onnx_path: str):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path)
    sd = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in m.graph.initializer if i.name.startswith("conv")}
    missing = sp.load_state_dict(sd, strict=False)
    assert not [k for k in missing.missing_keys if k.startswith("conv")], missing
    return sp


def quantile(flat, q):
    """torch.quantile (linear interpolation); sort-based path when exporting to ONNX."""
    if not torch.onnx.is_in_onnx_export():
        return flat.quantile(q, dim=1)
    n = flat.shape[1]
    pos = q * (n - 1)
    lo, frac = int(pos), pos - int(pos)
    s = torch.sort(flat, dim=1)[0]
    return s[:, lo] * (1 - frac) + s[:, min(lo + 1, n - 1)] * frac


def gaussian_kernel1d(sigma, device):
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def gblur(x, sigma):
    k = gaussian_kernel1d(sigma, x.device)
    r = (len(k) - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


class ScatterInvariantNorm(nn.Module):
    """SIN: closed-form inversion of the smooth scattering + exposure model I = g*J + o.
    For g, o smooth at scale sigma, z = (I - mu_sigma) / s_sigma is invariant to (g, o).
    The floor k*sigma_n (robust sensor-noise estimate) stops noise amplification where the medium
    has removed the signal. Output is mapped back to [0,1] for the SuperPoint-space encoder."""
    def __init__(self, sigma=16.0, k=3.0, eps=2.0 / 255, gain=0.18):
        super().__init__()
        self.sigma, self.k, self.eps, self.gain = sigma, k, eps, gain

    def forward(self, img):
        mu = gblur(img, self.sigma)
        var = gblur(img * img, self.sigma) - mu * mu
        s = torch.sqrt(var.clamp(min=0) + 1e-12)
        hp = (img - gblur(img, 1.0)).flatten(1)
        med = quantile(hp, 0.5)[:, None]
        sn = 1.4826 * quantile((hp - med).abs(), 0.5)[:, None, None, None]
        z = (img - mu) / (s + self.k * sn + self.eps)
        return (0.5 + self.gain * z).clamp(0, 1)


class ScatterStem(nn.Module):
    def __init__(self, ch=32, t_min=0.05):
        super().__init__()
        self.t_min = t_min
        self.enc = nn.Sequential(
            nn.Conv2d(1, ch, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, 2, 1), nn.ReLU(True),            # /2
            nn.Conv2d(ch, ch, 3, 2, 1), nn.ReLU(True),            # /4
            nn.Conv2d(ch, ch, 3, 1, 2, dilation=2), nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, 1, 4, dilation=4), nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, 1, 8, dilation=8), nn.ReLU(True),
        )
        # heads: transmission t, effective gain g (= exposure gain * t), effective offset o
        self.head = nn.Conv2d(ch + 3, 3, 3, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.0)

    def forward(self, img):
        f = self.enc(img)
        flat = img.flatten(1)
        ctx = torch.stack([quantile(flat, 0.01), quantile(flat, 0.99), flat.mean(1)], 1)
        ctx = ctx[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])
        h = self.head(torch.cat([f, ctx], 1))
        h = F.interpolate(h, size=img.shape[-2:], mode="bilinear", align_corners=False)
        t = torch.sigmoid(h[:, :1] + 2.0).clamp(self.t_min, 1.0)
        g = torch.exp(h[:, 1:2]).clamp(0.02, 8.0)   # identity at init
        o = h[:, 2:3]                                # identity at init
        j = ((img - o) / g).clamp(-0.5, 1.5)         # inverted scene radiance
        return t, g, o, j


class ScatterStemV3(nn.Module):
    """Smooth physics maps: (t, g, o) are predicted on the 1/8 grid with reflect padding and
    bilinearly upsampled (scattering and exposure fields are spatially smooth); inversion gain is
    bounded (g >= g_min) so the inverted radiance never amplifies sensor noise by more than 1/g_min."""
    def __init__(self, ch=32, t_min=0.05, g_min=0.1):
        super().__init__()
        self.t_min, self.g_min = t_min, g_min
        c = lambda i, o, s=1, d=1: nn.Conv2d(i, o, 3, s, d, dilation=d, padding_mode="reflect")
        self.enc = nn.Sequential(c(1, ch), nn.ReLU(True), c(ch, ch, 2), nn.ReLU(True), c(ch, ch, 2), nn.ReLU(True),
                                 c(ch, ch, 2), nn.ReLU(True),                      # 1/8
                                 c(ch, ch, 1, 2), nn.ReLU(True), c(ch, ch, 1, 4), nn.ReLU(True), c(ch, ch, 1, 8), nn.ReLU(True))
        self.head = nn.Conv2d(ch + 3, 3, 3, 1, 1, padding_mode="reflect")
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img):
        f = self.enc(img)
        flat = img.flatten(1)
        ctx = torch.stack([quantile(flat, 0.01), quantile(flat, 0.99), flat.mean(1)], 1)
        ctx = ctx[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])
        h = F.interpolate(self.head(torch.cat([f, ctx], 1)), size=img.shape[-2:], mode="bilinear", align_corners=False)
        t = torch.sigmoid(h[:, :1] + 2.0).clamp(self.t_min, 1.0)
        g = torch.exp(h[:, 1:2]).clamp(self.g_min, 8.0)
        o = h[:, 2:3]
        j = ((img - o) / g).clamp(-0.5, 1.5)
        return t, g, o, j


class ScatterPoint(nn.Module):
    def __init__(self, teacher_onnx: str, use_stem=True, use_film=True, use_rel=True,
                 nms_radius=4, detection_threshold=0.0005, max_num_keypoints=None, remove_borders=4, stem_version=2,
                 use_sin=False):
        super().__init__()
        self.sp = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=None), teacher_onnx)
        self.use_stem, self.use_film, self.use_rel = use_stem, use_film, use_rel
        self.sin = ScatterInvariantNorm() if use_sin else None
        self.conf = dict(nms_radius=nms_radius, detection_threshold=detection_threshold,
                         max_num_keypoints=max_num_keypoints, remove_borders=remove_borders)
        if use_stem:
            self.stem = ScatterStemV3() if stem_version == 3 else ScatterStem()
            w = self.sp.conv1a.weight.data                    # (64,1,3,3)
            conv = nn.Conv2d(3, 64, 3, 1, 1)
            conv.weight.data.zero_()
            conv.weight.data[:, :1] = w
            conv.bias.data = self.sp.conv1a.bias.data.clone()
            self.sp.conv1a = conv
        if use_film:
            self.film = nn.Sequential(nn.Conv2d(2, 64, 3, 1, 1), nn.ReLU(True), nn.Conv2d(64, 256, 1))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        if use_rel:
            self.rel = nn.Sequential(nn.Conv2d(128 + 1, 64, 3, 1, 1), nn.ReLU(True), nn.Conv2d(64, 1, 1))
            nn.init.constant_(self.rel[-1].bias, 2.0)  # start ~0.88 reliability everywhere

    def dense(self, img):
        """img: (B,1,H,W) in [0,1]. Returns dict of dense maps at 1/8 res."""
        sp = self.sp
        out = {}
        if self.sin is not None:
            img = self.sin(img)
        if self.use_stem:
            t, g, o, j = self.stem(img)
            x = torch.cat([img, j, t], 1)
            out.update(t=t, g=g, o=o, j=j)
        else:
            x = img
            t = None
        x = sp.relu(sp.conv1a(x)); x = sp.relu(sp.conv1b(x)); x = sp.pool(x)
        x = sp.relu(sp.conv2a(x)); x = sp.relu(sp.conv2b(x)); x = sp.pool(x)
        x = sp.relu(sp.conv3a(x)); x = sp.relu(sp.conv3b(x)); x = sp.pool(x)
        x = sp.relu(sp.conv4a(x)); x = sp.relu(sp.conv4b(x))
        t8 = F.avg_pool2d(t, 8) if t is not None else torch.ones_like(x[:, :1])
        if self.use_film:
            gb = self.film(torch.cat([t8, torch.log(t8)], 1))
            g, b = gb[:, :128], gb[:, 128:]
            x = x * (1 + g) + b
        logits = sp.convPb(sp.relu(sp.convPa(x)))
        desc = F.normalize(sp.convDb(sp.relu(sp.convDa(x))), p=2, dim=1)
        rel = torch.sigmoid(self.rel(torch.cat([x, t8], 1))) if self.use_rel else None
        out.update(logits=logits, desc=desc, rel=rel, t8=t8)
        return out

    def heatmap(self, logits, rel=None):
        s = torch.softmax(logits, 1)[:, :-1]
        if rel is not None:
            s = s * rel
        b, _, h, w = s.shape
        return s.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)

    @torch.no_grad()
    def extract(self, img, max_kp=None, rel_power=1.0):
        """SuperPoint-style sparse output: list of (kpts[N,2] xy, scores[N], desc[N,256])."""
        d = self.dense(img)
        rel = d["rel"] ** rel_power if d["rel"] is not None else None
        scores = simple_nms(self.heatmap(d["logits"], rel), self.conf["nms_radius"])
        p = self.conf["remove_borders"]
        scores[:, :p] = -1; scores[:, :, :p] = -1; scores[:, -p:] = -1; scores[:, :, -p:] = -1
        res = []
        for i in range(img.shape[0]):
            kp = torch.nonzero(scores[i] > self.conf["detection_threshold"])
            sc = scores[i][kp[:, 0], kp[:, 1]]
            k = max_kp or self.conf["max_num_keypoints"]
            if k is not None:
                kp, sc = top_k_keypoints(kp, sc, k)
            kp = torch.flip(kp, [1]).float()
            de = sample_descriptors(kp[None], d["desc"][i:i + 1], 8)[0].t()
            res.append((kp, sc, de))
        return res
