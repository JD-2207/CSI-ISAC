"""Multi-gNB cooperative-localization autoencoder (roadmap "NEXT — multi-gNB").

`MultiAnchorAE` runs ONE shared CsiNet+ encoder over each anchor's CSI codeword,
zeros the codeword of any anchor a UE does not reach (the reach mask), and fuses
the per-anchor codewords by MASKED CONCATENATION before the localization head.
A single shared decoder reconstructs each anchor's CSI (joint ISAC), so the dual-
gNB arm keeps the same CSI-feedback deliverable as the single-gNB model.

Design is fixed (see thesis-roadmap): shared encoder + masked-concat fusion +
joint. n_gnb_use=1 reproduces the single-gNB control on the SAME code path, so the
1-vs-2 anchor A/B is architecture-controlled. The single-gNB MultiTaskAE is left
untouched; this file reuses its CsiNet+ encoder/decoder and LocHead verbatim.
"""

import torch
import torch.nn as nn

from CsinetPlus import Encoder as CsiEncoder, Decoder as CsiDecoder
from multitask_ae import LocHead, count_params


class MultiAnchorAE(nn.Module):
    """forward(channels, mag, mask) -> dict(z, csi, xy[, xy_logvar, loc_emb]).

    channels (B, G, 2, Nc, Nt) | mag (B, G) | mask (B, G) bool.
    A SHARED encoder maps each anchor to a length-`encoded_dim` codeword; codewords
    of unreached anchors are zeroed. The loc head reads the masked concat
    [z_0..z_{G-1} | mask bits | (mag*mask) bits], so in_dim = G*enc + G + G.
    """

    def __init__(self, encoded_dim, n_gnb, Nc=64, Nt=64, n_refine_nets=5,
                 loc_hidden=(256, 128), use_magnitude=True, loc_dropout=0.0,
                 out_activation="sigmoid", do_recon=True, loc_prob=False,
                 sigma_detached=True, loc_source="codeword"):
        super().__init__()
        if loc_source not in ("codeword", "channel_conv"):
            raise ValueError("loc_source must be 'codeword' or 'channel_conv'")
        self.n_gnb = n_gnb
        self.encoded_dim = encoded_dim
        self.Nc, self.Nt = Nc, Nt
        self.use_magnitude = use_magnitude
        self.do_recon = do_recon
        self.loc_prob = loc_prob
        self.loc_source = loc_source
        # shared backbone across anchors
        self.encoder = CsiEncoder(encoded_dim, Nc, Nt)
        self.decoder = CsiDecoder(encoded_dim, Nc, Nt, n_refine_nets) if do_recon else None
        # channel_conv loc source: the multi-gNB FULL-CIR direct-positioning UPPER BOUND, the
        # spec-faithful way (TR 38.843 sec 6.4.1 model input = CIR). A SHARED conv front-end
        # (mirroring MultiTaskAE.loc_conv / CsinetPlus.Encoder.conv stack) runs over each anchor's
        # full channel and SKIPS the fc bottleneck + quantization, so the fused loc head sees the
        # whole per-anchor CIR (no lossy compression) instead of the encoded_dim codeword. The
        # encoder/decoder still run for the recon deliverable; loc differs ONLY in information.
        if loc_source == "channel_conv":
            self.loc_conv = nn.Sequential(
                nn.Conv2d(2, 2, kernel_size=7, stride=1, padding=3, bias=True),
                nn.BatchNorm2d(num_features=2),
                nn.LeakyReLU(negative_slope=0.3),
                nn.Conv2d(2, 2, kernel_size=7, stride=1, padding=3, bias=True),
                nn.BatchNorm2d(num_features=2),
                nn.LeakyReLU(negative_slope=0.3),
            )
            per_anchor = 2 * Nc * Nt
        else:
            per_anchor = encoded_dim
        # loc head reads the assembled feature vector directly (mags folded in), so
        # LocHead's own magnitude path is off and in_dim carries everything.
        extra = n_gnb + (n_gnb if use_magnitude else 0)   # mask bits (+ per-anchor mags)
        loc_in = n_gnb * per_anchor + extra
        self.loc_head = LocHead(loc_in, loc_hidden, 2, use_magnitude=False,
                                dropout=loc_dropout, out_activation=out_activation,
                                loc_prob=loc_prob, sigma_detached=sigma_detached)
        _src = "" if loc_source == "codeword" else f",{loc_source}"
        self.name = f"MultiAnchorAE[csinet,G={n_gnb}{_src}{',prob' if loc_prob else ''}]"

    def forward(self, channels, mag=None, mask=None):
        B, G = channels.shape[0], channels.shape[1]
        if mask is None:
            mask = channels.new_ones(B, G, dtype=torch.bool)
        m = mask.float()                                   # (B, G)
        x = channels.reshape(B * G, *channels.shape[2:])   # (B*G, 2, Nc, Nt)
        z = self.encoder(x).reshape(B, G, self.encoded_dim)
        z = z * m.unsqueeze(-1)                            # zero unreached codewords
        if self.loc_source == "channel_conv":              # full-CIR upper bound (no compression)
            cf = self.loc_conv(x).reshape(B, G, -1)        # (B, G, 2*Nc*Nt)
            cf = cf * m.unsqueeze(-1)                       # zero unreached anchors
            feats = [cf.reshape(B, -1), m]                 # per-anchor conv'd CIR + reach bits
        else:
            feats = [z.reshape(B, G * self.encoded_dim), m]  # codewords + reach bits
        if self.use_magnitude:
            if mag is None:
                raise ValueError("use_magnitude=True but mag was not provided")
            feats.append(mag * m)                          # per-anchor mag, 0 where unreached
        loc_feat = torch.cat(feats, dim=1)

        out = {"z": z}
        if self.do_recon:
            csi = self.decoder(z.reshape(B * G, self.encoded_dim))
            out["csi"] = csi.reshape(B, G, *csi.shape[1:]) # (B, G, 2, Nc, Nt)
        if self.loc_prob:
            xy, xy_logvar = self.loc_head(loc_feat)
            out["xy"], out["xy_logvar"] = xy, xy_logvar
        else:
            out["xy"] = self.loc_head(loc_feat)
        out["loc_emb"] = self.loc_head._emb
        return out


if __name__ == "__main__":
    B, G, Nc, Nt, enc = 8, 2, 64, 64, 256
    ch = torch.randn(B, G, 2, Nc, Nt)
    mag = torch.randn(B, G)
    mask = torch.ones(B, G, dtype=torch.bool)
    mask[0, 1] = False
    for g in (1, 2):
        for src in ("codeword", "channel_conv"):
            net = MultiAnchorAE(enc, g, Nc, Nt, use_magnitude=True, loc_source=src)
            out = net(ch[:, :g], mag[:, :g], mask[:, :g])
            print(f"{net.name}: z{tuple(out['z'].shape)} csi{tuple(out['csi'].shape)} "
                  f"xy{tuple(out['xy'].shape)} | params {count_params(net):,}")
    print("done")
