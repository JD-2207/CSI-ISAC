"""Multi-task CSI feedback + localization autoencoder (steps 4 & 6).

`MultiTaskAE` wraps a compression autoencoder (Head A = reconstruction) and adds
Head B: an MLP reading the bottleneck codeword `z` directly to regress UE
position [X, Y] (codeword-direct localization, the core thesis design).

Two interchangeable backbones share the identical Head B / training code so they
are directly comparable:
  backbone="csinet"      -> repo CsiNet+ (CNN); shallow, the baseline.
  backbone="transformer" -> repo TransformerAE (attention over the angle axis);
                            the SOTA backbone (SwinCFNet/AiANet rationale) and a
                            stronger function approximator for the hard NLOS
                            CSI->position map.

Both decoders output unit-Frobenius CSI to match the normalized targets, so NMSE
is comparable across backbones. The magnitude side-info (log-Frobenius) is
optionally concatenated into Head B (path-loss distance cue).

TR 38.843 representation label (§5.1 / §7.1.2):
  * This is a TYPE-1 two-sided model (encoder=UE / decoder=gNB, jointly trained at
    a single entity), evaluated offline = Level-y-equivalent (Level-x = non-AI base).
  * CSI output = the EXPLICIT CHANNEL MATRIX in the angular-delay domain =
    §7.1.2 **Option 2b** (`decoder(z)` reconstructs the normalized channel H, the same
    object the feed provides; loss = element-wise NMSE on H). It is NOT Option 1b
    (precoding matrix in angular-delay), the spec's mainstream/stronger design that a
    faithful Rel-16 eType-II PMI implements -- which is exactly why eType-II >= MSE-DL
    on matched-overhead MU-MIMO sum-rate (the thesis "section 4c" story).
    [Corrects the earlier 3gpp-kpi-targets memory note that mislabeled us Option 1b.]
  * Rank-1 nuance (n_rx=1): the optimal single-user precoder is h*/||h||, so at rank-1
    Option 1b and 2b carry near-identical information -- the explicit-vs-precoding gap
    is mainly a rank>1 effect (38.843 sec 6.2.2.19). Migration to Option 1b = changing
    the TARGET/LOSS to per-subband eigenvector + SGCS (planned), best paired with rank 2/4.
  * Quantization (`code_bits`): sigmoid-bound + fixed uniform STE = §6.2.1 **Case 2-1**
    (fixed quantization-aware); baseline benchmark = Rel-16 eType-II codebook.
"""

import math

import torch
import torch.nn as nn

from CsinetPlus import Encoder as CsiEncoder, Decoder as CsiDecoder
from swin_ae import SwinEncoder, SwinDecoder


# --------------------------------------------------------- codeword quantizer
class _QuantizeSTE(torch.autograd.Function):
    """Uniform quantizer with straight-through gradient (CsiNet+ standard)."""

    @staticmethod
    def forward(ctx, x, levels):
        return torch.round(x * levels) / levels      # x in [0,1] -> (levels+1) bins

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def quantize_ste(x01, n_bits):
    """Quantize a [0,1]-bounded code to n_bits/element with STE."""
    return _QuantizeSTE.apply(x01, float(2 ** n_bits - 1))


# --------------------------------------------------------------- Transformer
class TransformerEncoder(nn.Module):
    """Tokens = `Nc` (angle) bins; each token carries its `Nt` (delay) profile
    lifted to `n_out_channels`. Attention runs across the angle bins.
    """

    def __init__(self, encoded_dim, Nc=64, Nt=64, n_heads=8, n_layers=3,
                 n_out_channels=8, code_activation="none"):
        super().__init__()
        self.Nc, self.Nt = Nc, Nt
        self.n_out_channels = n_out_channels
        self.d_model = Nt * n_out_channels
        self.lift = nn.Conv2d(2, n_out_channels, kernel_size=1)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=n_heads,
            dim_feedforward=4 * self.d_model, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        # learnable positional embedding: WHICH angle bin holds energy is the
        # direction/position cue; without it self-attention is permutation-invariant.
        self.pos_emb = nn.Parameter(torch.zeros(1, Nc, self.d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.norm = nn.LayerNorm(self.d_model)     # tame pre-LN residual-stream growth
        self.fc = nn.Linear(self.d_model * Nc, encoded_dim)
        # sigmoid bottleneck saturates -> z collapses to constant; keep linear unless
        # quantization needs a bounded code.
        self.code_act = nn.Sigmoid() if code_activation == "sigmoid" else nn.Identity()
        self.name = "TransformerAE"

    def forward(self, x):                          # x: (B, 2, Nc, Nt)
        out = self.lift(x)                         # (B, C, Nc, Nt)
        out = out.permute(0, 2, 1, 3).reshape(x.shape[0], self.Nc, self.d_model)
        out = self.norm(self.transformer(out + self.pos_emb))   # (B, Nc, d_model)
        out = out.reshape(x.shape[0], -1)
        return self.code_act(self.fc(out))         # (B, encoded_dim)


class TransformerDecoder(nn.Module):
    def __init__(self, encoded_dim, Nc=64, Nt=64, n_heads=8, n_layers=3,
                 n_out_channels=8):
        super().__init__()
        self.Nc, self.Nt = Nc, Nt
        self.n_out_channels = n_out_channels
        self.d_model = Nt * n_out_channels
        self.fc = nn.Linear(encoded_dim, Nc * self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=n_heads,
            dim_feedforward=4 * self.d_model, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pos_emb = nn.Parameter(torch.zeros(1, Nc, self.d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.proj = nn.Conv2d(n_out_channels, 2, kernel_size=1)
        self.name = "TransformerAE"

    def forward(self, z):                           # z: (B, encoded_dim)
        B = z.shape[0]
        out = self.fc(z).reshape(B, self.Nc, self.d_model)
        out = self.transformer(out + self.pos_emb)
        out = out.reshape(B, self.Nc, self.n_out_channels, self.Nt).permute(0, 2, 1, 3)
        out = self.proj(out)                        # (B, 2, Nc, Nt)
        # unit-Frobenius (match normalized targets, as CsiNet+ decoder does)
        norm = out.reshape(B, -1).norm(dim=1).clamp_min(1e-12).reshape(B, 1, 1, 1)
        return out / norm


# ------------------------------------------------------------------ Head B
class LocHead(nn.Module):
    """MLP: codeword (+ optional magnitude) -> [X, Y]. out_activation matches
    the data feed's position normalization (sigmoid -> [0,1] default).

    `fourier_features` > 0 enables a random Fourier-feature lift of the input
    (gamma(z) = [sin(2*pi*z@B), cos(2*pi*z@B)], B fixed ~ N(0, fourier_scale^2)),
    so the MLP can fit the high-frequency CSI->position map instead of fighting
    its spectral bias. Rationale: our map is non-smooth (KNN/smoothing fail,
    see localization-analysis); RFFs are the established fix (Tancik et al. 2020;
    Rahimi & Recht 2007). Default 0 = plain MLP (unchanged behavior).

    `loc_prob` makes the head probabilistic: the final layer emits `2*out_dim`
    values = `out_dim` means (through out_act) + `out_dim` raw log-variances, so
    the head predicts a diagonal Gaussian per UE (mean + aleatoric uncertainty)
    instead of a point estimate. forward then returns a (mean, logvar) tuple.
    Default False = point regression (unchanged behavior / byte-identical head).

    `prior_dim` > 0 appends a `prior_dim`-vector (a coarse fed-back position prior,
    see MultiTaskAE self-aided ISAC) to the head input. Default 0 = no prior
    (unchanged head).

    `sigma_detached` (only with loc_prob): the log-variance comes from a SEPARATE
    head that reads the feature DETACHED, instead of sharing the mean's final layer.
    So sigma trains as a passive calibrated error-estimator that cannot reshape the
    shared representation -- this lets the multi-task balance use a well-scaled MSE
    mean-loss (recon<->loc stays conditioned) while sigma is fit by a decoupled NLL
    term, fixing the NLL-scale recon collapse. forward still returns (mean, logvar)."""

    def __init__(self, in_dim, hidden=(256, 128), out_dim=2,
                 use_magnitude=True, dropout=0.0, out_activation="sigmoid",
                 fourier_features=0, fourier_scale=10.0, loc_prob=False, prior_dim=0,
                 sigma_detached=False):
        super().__init__()
        self.use_magnitude = use_magnitude
        self.fourier_features = fourier_features
        self.loc_prob = loc_prob
        self.out_dim = out_dim
        self.prior_dim = prior_dim
        self.sigma_detached = sigma_detached and loc_prob
        d_in = in_dim + (1 if use_magnitude else 0) + prior_dim
        if fourier_features > 0:
            # fixed (non-trainable) projection, registered as a buffer so it is
            # saved in the checkpoint and reproduced deterministically at load
            self.register_buffer("ff_B", torch.randn(d_in, fourier_features) * fourier_scale)
            d = 2 * fourier_features
        else:
            d = d_in
        feat_dim = d                              # width of the feature fed to the mlp
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h),
                       nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        # coupled prob head doubles the final width (means + log-variances); with a
        # detached sigma head the mlp emits the mean only and sigma gets its own head
        final = out_dim * 2 if (loc_prob and not self.sigma_detached) else out_dim
        layers.append(nn.Linear(d, final))
        self.mlp = nn.Sequential(*layers)
        if self.sigma_detached:
            self.logvar_head = nn.Sequential(
                nn.Linear(feat_dim, hidden[0]), nn.ReLU(inplace=True),
                nn.Linear(hidden[0], out_dim))
        acts = {"sigmoid": nn.Sigmoid(), "tanh": nn.Tanh(), "none": nn.Identity()}
        if out_activation not in acts:
            raise ValueError(f"out_activation must be one of {list(acts)}")
        self.out_act = acts[out_activation]
        self._emb = None                          # last chart embedding (set in forward)

    def forward(self, z, mag=None, prior=None):
        if self.use_magnitude:
            if mag is None:
                raise ValueError("use_magnitude=True but mag was not provided")
            z = torch.cat([z, mag], dim=1)
        if self.prior_dim > 0:
            if prior is None:
                raise ValueError("prior_dim>0 but prior was not provided")
            z = torch.cat([z, prior], dim=1)
        if self.fourier_features > 0:
            proj = (2.0 * math.pi) * (z @ self.ff_B)
            z = torch.cat([torch.sin(proj), torch.cos(proj)], dim=1)
        # split the mlp so the penultimate feature is exposed as the "chart"
        # embedding for the contrastive/channel-charting loss (param-identical to
        # self.mlp(z), so checkpoints stay compatible). self.mlp[-1] is the output Linear.
        self._emb = self.mlp[:-1](z)              # (B, hidden[-1]) chart embedding
        out = self.mlp[-1](self._emb)
        if self.loc_prob:
            if self.sigma_detached:               # sigma from a passive head (detached feature)
                return self.out_act(out), self.logvar_head(z.detach())
            mean, logvar = out[:, :self.out_dim], out[:, self.out_dim:]
            return self.out_act(mean), logvar     # mean in coord space, raw logvar
        return self.out_act(out)


# ------------------------------------------------------------------ model
class MultiTaskAE(nn.Module):
    """forward(x, mag) -> dict(z, csi, xy)."""

    def __init__(self, encoded_dim, Nc=64, Nt=64, backbone="csinet",
                 n_refine_nets=5, n_heads=8, n_layers=3,
                 loc_hidden=(256, 128), use_magnitude=True, loc_dropout=0.0,
                 loc_source="bottleneck", out_activation="sigmoid", code_bits=None,
                 loc_fourier_features=0, loc_fourier_scale=10.0, loc_prob=False,
                 self_aided=False, self_aided_gate_scale=0.15, loc_sigma_detached=False,
                 external_prior=False, prior_residual=False):
        super().__init__()
        # code_bits: if set, the bottleneck is sigmoid-bounded then uniformly
        # quantized to `code_bits` bits/element (STE) -> feedback = encoded_dim*code_bits
        # bits, for a fair bit-budget comparison with Type-II/CS. None = continuous.
        self.code_bits = code_bits
        if backbone not in ("csinet", "transformer", "swin"):
            raise ValueError("backbone must be 'csinet', 'transformer', or 'swin'")
        if loc_source not in ("bottleneck", "decoder", "channel", "channel_conv"):
            raise ValueError("loc_source must be 'bottleneck', 'decoder', 'channel', or 'channel_conv'")
        if loc_source == "decoder" and backbone != "csinet":
            raise NotImplementedError("loc_source='decoder' only for csinet backbone")

        # self-aided ISAC: a 2nd refinement round feeds the confidence-gated
        # round-1 position estimate back as a coarse prior into BOTH decoder and
        # loc head (GPS-free version of FLnet's external-GPS prior; roadmap #1).
        # Needs the probabilistic head (the gate reads round-1 sigma) and the
        # bottleneck loc source (round-2 reads the codeword, not decoder feats).
        self.self_aided = self_aided
        self.self_aided_gate_scale = self_aided_gate_scale
        # external_prior: feed a GENUINE external coarse-position prior ([x, y, conf],
        # e.g. noisy GPS) into the decoder + loc head in a single pass -- the
        # EXTERNAL-information counterpart of self_aided (roadmap #1). Tests whether
        # independent side-info helps where a self-DERIVED prior was redundant.
        # Mutually exclusive with self_aided; reuses the same prior_fuse + loc-head hook.
        self.external_prior = external_prior
        # prior_residual: predict the position as prior_xy + learned_delta (delta zero-init
        # => untrained == pure prior passthrough), instead of regressing xy from a concat
        # where the prior is just 3 of ~259 features (which floors a perfect prior at ~7 m).
        # Lets an accurate external prior dominate; CSI only supplies the correction.
        self.prior_residual = prior_residual and external_prior
        if self_aided and external_prior:
            raise ValueError("self_aided and external_prior are mutually exclusive")
        if self_aided:
            if loc_source != "bottleneck":
                raise NotImplementedError("self_aided requires loc_source='bottleneck'")
            loc_prob = True                         # gate needs round-1 (mu, sigma)
        if external_prior and loc_source != "bottleneck":
            raise NotImplementedError("external_prior requires loc_source='bottleneck'")
        # 3-vector prior = [x, y, confidence] (self-derived under self_aided, external otherwise)
        self._prior_dim = 3 if (self_aided or external_prior) else 0

        self.backbone = backbone
        if backbone == "csinet":
            self.encoder = CsiEncoder(encoded_dim, Nc, Nt)
            self.decoder = CsiDecoder(encoded_dim, Nc, Nt, n_refine_nets)
        elif backbone == "swin":
            self.encoder = SwinEncoder(encoded_dim, Nc, Nt)
            self.decoder = SwinDecoder(encoded_dim, Nc, Nt)
        else:
            self.encoder = TransformerEncoder(encoded_dim, Nc, Nt, n_heads, n_layers)
            self.decoder = TransformerDecoder(encoded_dim, Nc, Nt, n_heads, n_layers)

        self.loc_source = loc_source
        self.use_magnitude = use_magnitude
        self.loc_prob = loc_prob
        self.loc_sigma_detached = loc_sigma_detached and loc_prob
        loc_in = encoded_dim if loc_source == "bottleneck" else 2 * Nc * Nt
        if self.prior_residual and loc_prob:
            raise NotImplementedError("prior_residual currently supports the point loc head only")
        # residual mode: head emits a raw delta (no output squashing); pos = prior + delta
        _loc_out_act = "none" if self.prior_residual else out_activation
        self.loc_head = LocHead(loc_in, loc_hidden, 2, use_magnitude,
                                loc_dropout, _loc_out_act,
                                fourier_features=loc_fourier_features,
                                fourier_scale=loc_fourier_scale, loc_prob=loc_prob,
                                prior_dim=self._prior_dim,
                                sigma_detached=loc_sigma_detached)
        # channel_conv loc source: the FULL-CIR direct-positioning upper bound the spec-
        # faithful way (TR 38.843 sec 6.4.1 model input = CIR; sec 6.4.2.4 = hold the
        # model, vary the input). The full channel passes through a conv front-end MIRRORING
        # the CsiNet+ encoder's conv stack (CsinetPlus.Encoder.conv_block1/2) but SKIPS the
        # fc bottleneck + quantization -> the loc head gets the same conv inductive bias as
        # the codeword arm, differing ONLY in information (no lossy compression). This makes
        # the upper bound fair vs the raw-MLP loc_source='channel' (which has no conv prior).
        if loc_source == "channel_conv":
            self.loc_conv = nn.Sequential(
                nn.Conv2d(2, 2, kernel_size=7, stride=1, padding=3, bias=True),
                nn.BatchNorm2d(num_features=2),
                nn.LeakyReLU(negative_slope=0.3),
                nn.Conv2d(2, 2, kernel_size=7, stride=1, padding=3, bias=True),
                nn.BatchNorm2d(num_features=2),
                nn.LeakyReLU(negative_slope=0.3),
            )
        if self.prior_residual:                    # zero-init delta => untrained == pure prior
            nn.init.zeros_(self.loc_head.mlp[-1].weight)
            nn.init.zeros_(self.loc_head.mlp[-1].bias)
        # decoder-side prior fusion: residual map (z, prior) -> delta added to z.
        # Last layer zero-init so at init round-2 z_dec == z (baseline-equivalent
        # start; the refinement is learned from there).
        if self_aided or external_prior:
            self.prior_fuse = nn.Sequential(
                nn.Linear(encoded_dim + self._prior_dim, encoded_dim),
                nn.ReLU(inplace=True), nn.Linear(encoded_dim, encoded_dim))
            nn.init.zeros_(self.prior_fuse[-1].weight)
            nn.init.zeros_(self.prior_fuse[-1].bias)
        _tag = ",self_aided" if self_aided else (",external_prior" if external_prior else "")
        self.name = f"MultiTaskAE[{backbone},{loc_source}{_tag}]"

        self._feat = None
        if loc_source == "decoder":
            self.decoder.conv_block1.register_forward_hook(self._grab_feat)

    def _grab_feat(self, module, inp, out):
        self._feat = out

    def forward(self, x, mag=None, prior=None):
        z = self.encoder(x)
        if self.code_bits:                         # sigmoid-bound + uniform quantize (STE)
            z = quantize_ste(torch.sigmoid(z), self.code_bits)
        if self.self_aided:
            return self._forward_self_aided(x, z, mag)
        if self.external_prior:
            return self._forward_external_prior(x, z, mag, prior)
        csi = self.decoder(z)
        if self.loc_source == "bottleneck":
            loc_in = z
        elif self.loc_source == "channel":           # dedicated full-CIR direct positioning:
            loc_in = x.reshape(x.shape[0], -1)        # loc head reads the FULL uncompressed channel
        elif self.loc_source == "channel_conv":       # full-CIR + conv prior = spec-faithful upper bound
            loc_in = self.loc_conv(x).reshape(x.shape[0], -1)
        else:                                         # decoder feature map (hooked)
            loc_in = self._feat.reshape(x.shape[0], -1)
        if self.loc_prob:
            xy, xy_logvar = self.loc_head(loc_in, mag)
            return {"z": z, "csi": csi, "xy": xy, "xy_logvar": xy_logvar,
                    "loc_emb": self.loc_head._emb}
        xy = self.loc_head(loc_in, mag)
        return {"z": z, "csi": csi, "xy": xy, "loc_emb": self.loc_head._emb}

    def _forward_self_aided(self, x, z, mag):
        """Two-round closed loop. Round 1 estimates (mu1, sigma1) with no prior;
        the confidence-gated mu1 is fed back as a coarse prior into the decoder
        and loc head for the refined round 2. Primary outputs (csi/xy/xy_logvar)
        are the REFINED round-2 results so eval/loss pick them up unchanged; the
        round-1 outputs are exposed (`*_r1`) for the auxiliary anchor loss."""
        B = x.shape[0]
        # round 1: uninformed prior = scene centre, zero confidence
        neutral = z.new_tensor([0.5, 0.5, 0.0]).expand(B, 3)
        csi1 = self.decoder(z)
        mu1, logvar1 = self.loc_head(z, mag, prior=neutral)
        # confidence gate: g in (0,1], high when round-1 sigma is small. Pull the
        # prior toward the scene centre (neutral) when uncertain, so a low-quality
        # round-1 estimate cannot mislead round 2.
        sig1 = torch.exp(0.5 * logvar1).mean(dim=1, keepdim=True)        # norm-unit sigma
        g = torch.exp(-(sig1 / self.self_aided_gate_scale) ** 2)         # (B,1)
        mu1_gated = g * mu1 + (1.0 - g) * 0.5
        prior = torch.cat([mu1_gated, g], dim=1)                         # (B,3)
        # round 2: inject the prior into decoder (residual) and loc head
        z_dec = z + self.prior_fuse(torch.cat([z, prior], dim=1))
        csi2 = self.decoder(z_dec)
        mu2, logvar2 = self.loc_head(z, mag, prior=prior)
        return {"z": z, "csi": csi2, "xy": mu2, "xy_logvar": logvar2,
                "csi_r1": csi1, "xy_r1": mu1, "xy_logvar_r1": logvar1, "gate_g": g,
                "loc_emb": self.loc_head._emb}

    def _forward_external_prior(self, x, z, mag, prior):
        """Single pass with a GENUINE external coarse-position prior (prior=[x, y, conf]
        in normalized coords, e.g. noisy GPS). The prior is fused into the decoder via
        the zero-init residual (untrained == baseline) and appended to the loc-head
        input -- identical machinery to self_aided, but the prior carries INDEPENDENT
        information instead of being re-derived from the codeword. The caller supplies
        the prior (the noise model / GPS sigma lives in the training loop)."""
        if prior is None:
            raise ValueError("external_prior=True but no prior passed to forward()")
        z_dec = z + self.prior_fuse(torch.cat([z, prior], dim=1))
        csi = self.decoder(z_dec)
        if self.loc_prob:
            xy, xy_logvar = self.loc_head(z, mag, prior=prior)
            return {"z": z, "csi": csi, "xy": xy, "xy_logvar": xy_logvar,
                    "loc_emb": self.loc_head._emb}
        out = self.loc_head(z, mag, prior=prior)
        if self.prior_residual:                    # pos = prior_xy + learned delta (clamped to [0,1])
            xy = (prior[:, :2] + out).clamp(0.0, 1.0)
        else:
            xy = out
        return {"z": z, "csi": csi, "xy": xy, "loc_emb": self.loc_head._emb}


# backward-compatible alias
class MultiTaskCsiNet(MultiTaskAE):
    def __init__(self, encoded_dim, Nc=64, Nt=64, n_refine_nets=5, **kw):
        super().__init__(encoded_dim, Nc, Nt, backbone="csinet",
                         n_refine_nets=n_refine_nets, **kw)


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def count_macs(module, *example_inputs):
    """Multiply-accumulate count for ONE forward pass, via Conv2d/Linear hooks (the only
    op types in CsiNet+). Real-value OPERATIONS (FLOPs) ~= 2 * MACs (a multiply + an add
    each) = the TR 38.843 sec 6.1 'number of real-value operations' metric, counted
    analytically (platform-independent; BatchNorm/activation costs are negligible and
    omitted by the standard convention). `example_inputs` = the forward() args (e.g. a
    dummy x for an encoder, or a dummy codeword z for a decoder)."""
    macs = [0]

    def _prod(shape):
        n = 1
        for s in shape:
            n *= int(s)
        return n

    def hook_conv(m, inp, out):                # MACs = |out| * (Cin/groups * kH * kW)
        per = (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        macs[0] += _prod(out.shape) * per

    def hook_lin(m, inp, out):                 # MACs = |out elements| * in_features
        macs[0] += _prod(out.shape) * m.in_features

    handles = []
    for mod in module.modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(hook_conv))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(hook_lin))
    was_training = module.training
    module.eval()
    with torch.no_grad():
        module(*example_inputs)
    if was_training:
        module.train()
    for h in handles:
        h.remove()
    return macs[0]


if __name__ == "__main__":
    B, Nc, Nt, enc = 8, 64, 64, 256
    x = torch.randn(B, 2, Nc, Nt)
    mag = torch.randn(B, 1)
    for bb in ("csinet", "transformer"):
        net = MultiTaskAE(enc, Nc, Nt, backbone=bb, use_magnitude=True)
        out = net(x, mag)
        print(f"{net.name}: z{tuple(out['z'].shape)} csi{tuple(out['csi'].shape)} "
              f"xy{tuple(out['xy'].shape)} | params {count_params(net):,} "
              f"(enc {count_params(net.encoder):,}, dec {count_params(net.decoder):,})")
    print("done")
