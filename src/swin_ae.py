"""Swin-style conv + windowed-attention hybrid backbone for CSI feedback (upgrade #2).

Drop-in encoder/decoder for `MultiTaskAE` (backbone="swin"), matching the
CsiNet+/Transformer interface exactly:
    SwinEncoder(x: (B,2,Nc,Nt)) -> z: (B, encoded_dim)
    SwinDecoder(z: (B, encoded_dim)) -> csi: (B,2,Nc,Nt)   [unit-Frobenius]

Self-contained Swin Transformer blocks (W-MSA + shifted-window MSA with relative
position bias and the canonical attention mask), a conv stem/head for local
features, and hierarchical patch-merging / patch-expanding. Rationale: SwinCFNet
/ AiANet show windowed-attention conv-hybrids beat plain CNNs *and* plain ViTs on
CSI reconstruction -- the proper upgrade over the benched plain TransformerAE
(which lost 2.4x to CsiNet+). Window attention keeps it O(N) per window instead
of O(N^2) global, so it scales to the 64x64 angle-delay map.

Assumes a square Nc==Nt that is divisible down through the merge stages
(64 -> 32 -> 16 -> 8 with window_size 8).
"""
import torch
import torch.nn as nn


# --------------------------------------------------------------- window helpers
def window_partition(x, ws):
    """(B, H, W, C) -> (num_windows*B, ws, ws, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)


def window_reverse(windows, ws, H, W):
    """(num_windows*B, ws, ws, C) -> (B, H, W, C)."""
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Multi-head self-attention within a window, with relative position bias."""

    def __init__(self, dim, ws, n_heads, drop=0.0):
        super().__init__()
        self.dim, self.ws, self.n_heads = dim, ws, n_heads
        self.scale = (dim // n_heads) ** -0.5

        # relative position bias table + index (canonical Swin)
        self.rpb_table = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), n_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws),
                                            indexing="ij"))           # (2, ws, ws)
        coords_flat = torch.flatten(coords, 1)                        # (2, ws*ws)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]       # (2, N, N)
        rel = rel.permute(1, 2, 0).contiguous()                      # (N, N, 2)
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("rel_index", rel.sum(-1))               # (N, N)
        nn.init.trunc_normal_(self.rpb_table, std=0.02)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(drop)
        self.proj_drop = nn.Dropout(drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        Bn, N, C = x.shape                                           # N = ws*ws
        qkv = self.qkv(x).reshape(Bn, N, 3, self.n_heads, C // self.n_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                             # (Bn, nh, N, hd)
        attn = (q @ k.transpose(-2, -1)) * self.scale               # (Bn, nh, N, N)
        bias = self.rpb_table[self.rel_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(Bn // nW, nW, self.n_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.n_heads, N, N)
        attn = self.attn_drop(self.softmax(attn))
        x = (attn @ v).transpose(1, 2).reshape(Bn, N, C)
        return self.proj_drop(self.proj(x))


class SwinBlock(nn.Module):
    """Pre-LN Swin block: (S)W-MSA + MLP with residuals. Auto-downgrades to plain
    W-MSA (no shift) when the feature map is <= one window."""

    def __init__(self, dim, input_res, n_heads, ws=8, shift=0, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        H, W = input_res
        self.input_res = input_res
        self.ws = ws
        self.shift = shift
        if min(H, W) <= ws:                       # global attention within one window
            self.ws, self.shift = min(H, W), 0

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, self.ws, n_heads, drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))

        attn_mask = self._build_mask(H, W) if self.shift > 0 else None
        self.register_buffer("attn_mask", attn_mask)

    def _build_mask(self, H, W):
        ws, shift = self.ws, self.shift
        img_mask = torch.zeros((1, H, W, 1))
        spans = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for h in spans:
            for w in spans:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mw = window_partition(img_mask, ws).view(-1, ws * ws)
        mask = mw.unsqueeze(1) - mw.unsqueeze(2)
        return mask.masked_fill(mask != 0, -100.0).masked_fill(mask == 0, 0.0)

    def forward(self, x):                         # x: (B, H*W, C)
        H, W = self.input_res
        B, L, C = x.shape
        ws, shift = self.ws, self.shift
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
        xw = window_partition(x, ws).view(-1, ws * ws, C)
        aw = self.attn(xw, mask=self.attn_mask).view(-1, ws, ws, C)
        x = window_reverse(aw, ws, H, W)
        if shift > 0:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))
        x = shortcut + x.view(B, H * W, C)
        return x + self.mlp(self.norm2(x))


def _stage(dim, res, depth, n_heads, ws):
    """A run of `depth` Swin blocks alternating no-shift / shifted windows."""
    return nn.ModuleList([
        SwinBlock(dim, res, n_heads, ws=ws, shift=(0 if i % 2 == 0 else ws // 2))
        for i in range(depth)
    ])


class PatchMerging(nn.Module):
    """2x2 -> 1 downsample: (B, H*W, C) -> (B, H/2*W/2, 2C)."""

    def __init__(self, input_res, dim):
        super().__init__()
        self.input_res = input_res
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        H, W = self.input_res
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x0, x1, x2, x3 = x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]
        x = torch.cat([x0, x1, x2, x3], -1).view(B, -1, 4 * C)
        return self.reduction(self.norm(x))


class PatchExpand(nn.Module):
    """1 -> 2x2 upsample: (B, H*W, C) -> (B, 2H*2W, C/2)."""

    def __init__(self, input_res, dim):
        super().__init__()
        self.input_res = input_res
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x):
        H, W = self.input_res
        B, L, C = x.shape
        x = self.expand(x).view(B, H, W, 2 * C)
        x = x.view(B, H, W, 2, 2, C // 2).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, 2 * H, 2 * W, C // 2).view(B, 4 * L, C // 2)
        return self.norm(x)


# --------------------------------------------------------------------- encoder
class SwinEncoder(nn.Module):
    def __init__(self, encoded_dim, Nc=64, Nt=64, embed_dim=32,
                 depths=(2, 2, 2, 2), window_size=8):
        super().__init__()
        assert Nc == Nt, "SwinEncoder assumes a square angle-delay map"
        self.Nc, self.Nt = Nc, Nt
        self.stem = nn.Sequential(nn.Conv2d(2, embed_dim, 3, padding=1), nn.GELU())

        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()
        res, dim = Nc, embed_dim
        for i, d in enumerate(depths):
            heads = max(2, dim // 16)
            self.stages.append(_stage(dim, (res, res), d, heads, window_size))
            if i < len(depths) - 1:
                self.merges.append(PatchMerging((res, res), dim))
                res, dim = res // 2, dim * 2
            else:
                self.final_res, self.final_dim = res, dim
        self.norm = nn.LayerNorm(self.final_dim)
        self.fc = nn.Linear(self.final_res * self.final_res * self.final_dim, encoded_dim)
        self.name = "SwinAE"

    def forward(self, x):                         # (B, 2, Nc, Nt)
        B = x.shape[0]
        x = self.stem(x).flatten(2).transpose(1, 2)   # (B, Nc*Nt, embed_dim)
        for i, stage in enumerate(self.stages):
            for blk in stage:
                x = blk(x)
            if i < len(self.merges):
                x = self.merges[i](x)
        x = self.norm(x).reshape(B, -1)
        return self.fc(x)                              # (B, encoded_dim)


# --------------------------------------------------------------------- decoder
class SwinDecoder(nn.Module):
    def __init__(self, encoded_dim, Nc=64, Nt=64, embed_dim=32,
                 depths=(2, 2, 2, 2), window_size=8):
        super().__init__()
        assert Nc == Nt, "SwinDecoder assumes a square angle-delay map"
        self.Nc, self.Nt = Nc, Nt
        n_down = len(depths) - 1
        self.start_res = Nc // (2 ** n_down)               # e.g. 8
        self.start_dim = embed_dim * (2 ** n_down)         # e.g. 8*embed_dim
        self.fc = nn.Linear(encoded_dim, self.start_res * self.start_res * self.start_dim)

        self.stages = nn.ModuleList()
        self.expands = nn.ModuleList()
        res, dim = self.start_res, self.start_dim
        rev_depths = list(reversed(depths))
        for i, d in enumerate(rev_depths):
            heads = max(2, dim // 16)
            self.stages.append(_stage(dim, (res, res), d, heads, window_size))
            if i < len(rev_depths) - 1:
                self.expands.append(PatchExpand((res, res), dim))
                res, dim = res * 2, dim // 2
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(dim, 2, 3, padding=1))
        self.name = "SwinAE"

    def forward(self, z):                         # (B, encoded_dim)
        B = z.shape[0]
        x = self.fc(z).view(B, self.start_res * self.start_res, self.start_dim)
        for i, stage in enumerate(self.stages):
            for blk in stage:
                x = blk(x)
            if i < len(self.expands):
                x = self.expands[i](x)
        x = self.norm(x)
        side = self.Nc
        x = x.transpose(1, 2).reshape(B, -1, side, side)   # (B, embed_dim, Nc, Nt)
        out = self.head(x)                                 # (B, 2, Nc, Nt)
        norm = out.reshape(B, -1).norm(dim=1).clamp_min(1e-12).reshape(B, 1, 1, 1)
        return out / norm                                  # unit-Frobenius (match targets)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    # CPU smoke test: shapes + param counts (no GPU; safe alongside training).
    B, Nc, Nt, enc = 4, 64, 64, 256
    x = torch.randn(B, 2, Nc, Nt)
    encd = SwinEncoder(enc, Nc, Nt)
    decd = SwinDecoder(enc, Nc, Nt)
    z = encd(x)
    y = decd(z)
    print(f"x{tuple(x.shape)} -> z{tuple(z.shape)} -> csi{tuple(y.shape)}")
    assert z.shape == (B, enc), z.shape
    assert y.shape == x.shape, y.shape
    fro = y.reshape(B, -1).norm(dim=1)
    print(f"output Frobenius norms (should be ~1): {fro.tolist()}")
    print(f"encoder params {count_params(encd):,} | decoder params {count_params(decd):,} "
          f"| total {count_params(encd)+count_params(decd):,}")
    print("SWIN SHAPE SMOKE TEST PASSED")
