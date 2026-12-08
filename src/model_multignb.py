"""Modelo multiestacion: el mismo CsiNet+ sobre el canal de cada estacion y una sola cabeza de
posicion para todas."""

import torch

from model import CsiNucleo, LocHead


class MultiAnchorAE(CsiNucleo):
    """forward(channels, mag, mask) -> dict(z, csi, xy, xy_logvar).

    channels (B, n_gnb, 2*n_rx, Nc, Nt) | mag (B, n_gnb) | mask (B, n_gnb) bool. La cabeza de
    posicion lee [z_0 .. z_{n_gnb-1} | bits de alcance | log-magnitud por estacion (0 donde no
    alcanza)], de entrada n_gnb*encoded_dim + n_gnb (+ n_gnb con use_magnitude).
    """

    def __init__(self, encoded_dim, n_gnb, Nc=64, Nt=64, n_refine_nets=5, loc_hidden=(256, 128),
                 use_magnitude=True, code_bits=None, n_pol=1, n_rx=1):
        super().__init__(encoded_dim, Nc, Nt, n_refine_nets, n_pol=n_pol, n_rx=n_rx,
                         code_bits=code_bits)
        self.n_gnb = n_gnb
        self.use_magnitude = use_magnitude
        extra = n_gnb + (n_gnb if use_magnitude else 0)
        # la magnitud ya va en la entrada de la cabeza, que no tiene su propia via
        self.loc_head = LocHead(n_gnb * encoded_dim + extra, loc_hidden, 2, use_magnitude=False)

    def forward(self, channels, mag=None, mask=None):
        B, n_gnb = channels.shape[0], channels.shape[1]
        if mask is None:
            mask = channels.new_ones(B, n_gnb, dtype=torch.bool)
        m = mask.float()
        # todas las estaciones de todos los terminales como un lote: (B*n_gnb, 2*n_rx, Nc, Nt)
        x = channels.reshape(B * n_gnb, *channels.shape[2:])
        # solo los pares alcanzados pasan por el codificador y el decodificador: los canales a cero
        # de las estaciones no alcanzadas sesgarian las estadisticas de su BatchNorm
        sel = mask.reshape(-1)
        z = x.new_zeros(B * n_gnb, self.encoded_dim)
        z[sel] = self.codifica(x[sel]).to(z.dtype)
        z = z.reshape(B, n_gnb, self.encoded_dim)
        ze = z * m.unsqueeze(-1)
        feats = [ze.reshape(B, n_gnb * self.encoded_dim), m]
        if self.use_magnitude:
            if mag is None:
                raise ValueError("use_magnitude=True but mag was not provided")
            feats.append(mag * m)
        loc_feat = torch.cat(feats, dim=1)

        csi = x.new_zeros(x.shape)
        csi[sel] = self.decodifica(ze.reshape(B * n_gnb, self.encoded_dim)[sel]).to(csi.dtype)
        out = {"z": z, "csi": csi.reshape(B, n_gnb, *channels.shape[2:])}
        out["xy"], out["xy_logvar"] = self.loc_head(loc_feat)
        return out
