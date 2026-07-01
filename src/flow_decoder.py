"""BS-side generative CSI decoder via flow matching (Park, Lee, Sohrabi, Andrews,
arXiv 2605.08628, "Channel Geometry Preserving Generative Models for CSI Feedback
in MU-MIMO"). THE REAL FIX for the §4c matched-overhead MU-MIMO finding.

Motivation: an MSE-trained deterministic decoder approximates the conditional MEAN
E[h|z], a 'centroid' that collapses the inter-user channel geometry RZF nulling needs;
a precoding-aware LOSS on the same deterministic net can't fix this (it converges to a
sum-rate-weighted centroid -- verified negative in exp_beam_loss). The fix is
ARCHITECTURAL: learn the feedback-conditioned channel distribution p(h|z) with a
flow-matching generative model and produce a posterior-CONSISTENT reconstruction
(a sample / posterior-guided transport endpoint) instead of the mean.

We implement the **flow-based CSI refiner** (paper Section III-B, the stabler variant):
anchor a learned flow ODE at the frozen MSE front-end estimate h_bar = D0(z) and
transport it toward p(h|z). Conditioned on the codeword z (our 'feedback bits') and a
Gaussian-Fourier time embedding. Deterministic at inference (eps=0) but posterior-guided
through its learned transport targets, not the Euclidean mean. Works on the angle-delay
CSI image (2, Nc, Nt); all eval transforms are unitary so geometry is preserved.

Training (conditional flow matching, paper eqs. 2-4), per (h_clean, z, h_bar):
    t ~ U(0,1), eps ~ N(0,I)
    h_t = (1-t)(h_bar + sigma0*eps) + t*h_clean      # straight-line OT path
    w   = h_clean - (h_bar + sigma0*eps)             # target transport direction
    loss = || phi_theta(h_t, z, t) - w ||^2
Inference (Algorithm 1, refiner mode): h(0)=h_bar; midpoint-integrate dh/dt=phi over
N_step; return h(1).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------- time / cond embeddings
class GaussianFourierTime(nn.Module):
    """Gaussian Fourier features of the flow time t (paper eq. 5), W fixed at init."""

    def __init__(self, n_freq=64, scale=10.0):
        super().__init__()
        self.register_buffer("W", torch.randn(n_freq) * scale)

    def forward(self, t):                                    # t: (B,) in [0,1]
        proj = 2 * math.pi * t[:, None] * self.W[None, :]    # (B, n_freq)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=1)  # (B, 2*n_freq)


# ------------------------------------------------------------- U-Net pieces
class ResBlock(nn.Module):
    """GroupNorm+SiLU+Conv x2 with FiLM(cond) injected after the first conv + skip
    (paper Fig. 2a). cond carries [time emb | codeword] info via per-channel scale/shift."""

    def __init__(self, in_ch, out_ch, cond_dim, groups=8):
        super().__init__()
        g_in = math.gcd(groups, in_ch)
        g_out = math.gcd(groups, out_ch)
        self.norm1 = nn.GroupNorm(g_in, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(g_out, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(cond)[:, :, None, None].chunk(2, dim=1)
        h = h * (1 + scale) + shift
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class FlowVectorField(nn.Module):
    """Multi-scale 2D U-Net vector field phi_theta(h(t), z, t) over the angle-delay
    CSI image (paper Section III-D, adapted to a 2D image instead of 1D-over-antenna).

    Conditioning (paper Sec III-D / Fig 2b): the time t enters every ResBlock via a
    Gaussian-Fourier embedding (FiLM). The FEEDBACK conditioning derived from b enters
    TWO ways: (i) the codeword z via the global FiLM cond vector, and -- crucially in the
    wideband image, where a single global vector is too weak to specify the detailed
    angle-delay structure (verified: z gets ignored, recon stays uncorrelated) -- (ii) a
    SPATIAL conditioning image cond_img (= the frozen front-end estimate h_bar = D0(z),
    the natural 'conditioning information derived from b' in image form) CONCATENATED at
    the input AND REINTRODUCED at every downsampling resolution (paper: 'reintroduced into
    the downsampling path at multiple resolutions ... rather than injecting it only once').
    cond_img_ch=0 recovers the global-only path (used by the narrowband diagnostic)."""

    def __init__(self, encoded_dim=256, base=64, ch_mult=(1, 2, 4), n_freq=64,
                 cond_dim=256, cond_img_ch=0):
        super().__init__()
        self.cond_img_ch = cond_img_ch
        self.time = GaussianFourierTime(n_freq)
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * n_freq + encoded_dim, cond_dim), nn.SiLU(),
            nn.Linear(cond_dim, cond_dim))
        chs = [base * m for m in ch_mult]
        self.in_conv = nn.Conv2d(2 + cond_img_ch, base, 3, padding=1)
        # down path: each level also takes cond_img re-fed at that resolution
        self.downs = nn.ModuleList()
        prev = base
        for c in chs:
            self.downs.append(ResBlock(prev + cond_img_ch, c, cond_dim))
            prev = c
        self.mid = ResBlock(prev, prev, cond_dim)
        # up path (skip-concat from matching down level)
        self.ups = nn.ModuleList()
        for c in reversed(chs):
            self.ups.append(ResBlock(prev + c, c, cond_dim))
            prev = c
        self.out_norm = nn.GroupNorm(math.gcd(8, prev), prev)
        self.out_conv = nn.Conv2d(prev, 2, 3, padding=1)
        self.n_levels = len(chs)

    def forward(self, h, z, t, cond_img=None):
        cond = self.cond_mlp(torch.cat([self.time(t), z], dim=1))
        if self.cond_img_ch:
            x = self.in_conv(torch.cat([h, cond_img], dim=1))
        else:
            x = self.in_conv(h)
        skips, cur = [], x
        for i, blk in enumerate(self.downs):
            if self.cond_img_ch:
                ci = (cond_img if cond_img.shape[-2:] == cur.shape[-2:]
                      else F.interpolate(cond_img, size=cur.shape[-2:], mode="area"))
                cur = blk(torch.cat([cur, ci], dim=1), cond)
            else:
                cur = blk(cur, cond)
            skips.append(cur)
            if i < self.n_levels - 1:
                cur = F.avg_pool2d(cur, 2)
        cur = self.mid(cur, cond)
        for i, blk in enumerate(self.ups):
            skip = skips[self.n_levels - 1 - i]
            if cur.shape[-1] != skip.shape[-1]:
                cur = F.interpolate(cur, size=skip.shape[-2:], mode="nearest")
            cur = blk(torch.cat([cur, skip], dim=1), cond)
            if i < self.n_levels - 1:
                cur = F.interpolate(cur, scale_factor=2, mode="nearest")
        return self.out_conv(F.silu(self.out_norm(cur)))


# --------------------------------------------------------------- the refiner
class FlowRefiner(nn.Module):
    """Flow-matching refiner wrapping a FlowVectorField. Stateless w.r.t. the frozen
    front end -- callers pass h_bar (= D0(z)) and z. sigma0 = perturbation around the
    front-end-centered source (paper q0 = N(h_bar, sigma0^2 I))."""

    def __init__(self, encoded_dim=256, base=64, ch_mult=(1, 2, 4), sigma0=0.1,
                 mode="refiner", prior_std=1.0, cond_on_hbar=False):
        super().__init__()
        assert mode in ("refiner", "direct")
        # cond_on_hbar: feed the front-end estimate h_bar as a SPATIAL conditioning image
        # (concat at input + multi-resolution reintroduction). Essential for the wideband
        # image where a global FiLM code vector alone is ignored (verified). 2 channels = re/im.
        self.cond_on_hbar = cond_on_hbar
        self.vf = FlowVectorField(encoded_dim=encoded_dim, base=base, ch_mult=ch_mult,
                                  cond_img_ch=2 if cond_on_hbar else 0)
        self.sigma0 = sigma0
        self.mode = mode                                     # refiner (Sec III-B) | direct (III-C)
        # direct-mode Gaussian-prior per-element std. Must MATCH the data's per-element
        # scale or the noise->data transport swamps the signal: unit-FROBENIUS CSI over
        # D elements has per-element std ~1/sqrt(D) (~0.011 for 2x64x64), so a default
        # N(0,1) prior is ~90x too large in the wideband image -> set prior_std~=data std.
        self.prior_std = prior_std

    def _source(self, h_clean, h_bar):
        """Flow source sample. refiner: N(h_bar, sigma0^2 I) (front-end-centered);
        direct: N(0, prior_std^2 I) (Gaussian prior -> posterior SAMPLING, paper Sec III-C)."""
        if self.mode == "direct":
            return self.prior_std * torch.randn_like(h_clean)
        return h_bar + self.sigma0 * torch.randn_like(h_clean)

    def flow_loss(self, h_clean, h_bar, z):
        """Conditional flow-matching loss (paper eq. 4). h_clean/h_bar: (B,2,Nc,Nt);
        z: (B,encoded_dim). h_bar, z come from the FROZEN front end (no grad)."""
        B = h_clean.shape[0]
        t = torch.rand(B, device=h_clean.device)
        src = self._source(h_clean, h_bar)
        tt = t[:, None, None, None]
        h_t = (1 - tt) * src + tt * h_clean
        w = h_clean - src                                    # target transport direction
        cond_img = h_bar if self.cond_on_hbar else None
        pred = self.vf(h_t, z, t, cond_img=cond_img)
        return F.mse_loss(pred, w)

    @torch.no_grad()
    def refine(self, h_bar, z, n_steps=10, bs=256, seed=0):
        """Midpoint ODE integration h(0)->h(1) (paper Algorithm 1), batched over UEs.
        refiner: start at h_bar (deterministic, eps=0). direct: start at N(0,I) sample
        (posterior sample; seeded for reproducibility). z conditions both."""
        outs = []
        for i in range(0, h_bar.shape[0], bs):
            zc = z[i:i + bs]
            hb = h_bar[i:i + bs]
            ci = hb if self.cond_on_hbar else None
            if self.mode == "direct":
                g = torch.Generator(device=h_bar.device).manual_seed(seed + i)
                h = self.prior_std * torch.randn(hb.shape, generator=g, device=h_bar.device)
            else:
                h = hb
            dt = 1.0 / n_steps
            B = h.shape[0]
            for n in range(n_steps):
                tn = torch.full((B,), n * dt, device=h.device)
                k1 = self.vf(h, zc, tn, cond_img=ci)
                k2 = self.vf(h + 0.5 * dt * k1, zc, tn + 0.5 * dt, cond_img=ci)
                h = h + dt * k2
            outs.append(h)
        return torch.cat(outs)


class EMA:
    """Exponential moving average of params (paper eq. 6) for stable inference."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(m, alpha=1 - self.decay)
        for s, m in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(m)
