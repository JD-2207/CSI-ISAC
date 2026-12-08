"""Modelo de una estacion: CsiNet+ con dos cabezas sobre el mismo codeword."""

import torch
import torch.nn as nn

from csinet import Encoder as CsiEncoder, Decoder as CsiDecoder


class LocHead(nn.Module):
    """Cabeza de posicion: perceptron multicapa del codeword (mas la log-magnitud, con
    use_magnitude) a [X, Y] en [0, 1] (sigmoide). Cada capa oculta es Linear, BatchNorm y ReLU.
    Devuelve (media, logvar): la log-varianza de la gaussiana diagonal sale de una cabeza aparte
    que lee la entrada desconectada del grafo, de modo que sigma no cambia la representacion
    compartida."""

    def __init__(self, in_dim, loc_hidden=(256, 128), out_dim=2, use_magnitude=True):
        super().__init__()
        self.use_magnitude = use_magnitude
        d = in_dim + (1 if use_magnitude else 0)
        feat_dim = d
        layers = []
        for h in loc_hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.mlp = nn.Sequential(*layers)
        self.logvar_head = nn.Sequential(
            nn.Linear(feat_dim, loc_hidden[0]), nn.ReLU(inplace=True),
            nn.Linear(loc_hidden[0], out_dim))
        self.out_act = nn.Sigmoid()

    def forward(self, z, mag=None):
        if self.use_magnitude:
            if mag is None:
                raise ValueError("use_magnitude=True but mag was not provided")
            z = torch.cat([z, mag], dim=1)
        return self.out_act(self.mlp(z)), self.logvar_head(z.detach())


class LocHeadCanal(nn.Module):
    """Posicion desde el canal reconstruido, no desde el codeword (el secuencial de FLnet,
    TWC 2024). Convolucion 3 x 3 de 8 canales con BatchNorm y ReLU sobre la salida del
    decodificador (B, 2 n_rx, Nc, Nt), promedio por bloques a una rejilla de unos 8 x 8 y LocHead
    encima."""

    def __init__(self, in_ch, Nc, Nt, loc_hidden=(256, 128), use_magnitude=True):
        super().__init__()
        k = (max(1, Nc // 8), max(1, Nt // 8))
        self.conv = nn.Sequential(nn.Conv2d(in_ch, 8, kernel_size=3, padding=1), nn.BatchNorm2d(8),
                                  nn.ReLU(inplace=True), nn.AvgPool2d(k, stride=k))
        self.cabeza = LocHead(8 * (Nc // k[0]) * (Nt // k[1]), loc_hidden, 2, use_magnitude)

    def forward(self, csi, mag=None):
        return self.cabeza(self.conv(csi).flatten(1), mag)


class CsiNucleo(nn.Module):
    """Codificador y decodificador CsiNet+, plegado de la entrada y cuantizacion del codeword:
    lo que comparten MultiTaskAE y model_multignb.MultiAnchorAE.

    codifica(x): (B, 2*n_rx, Nc, Nt) -> codeword (B, encoded_dim), cuantizado si code_bits.
    decodifica(z): codeword -> CSI reconstruida (B, 2*n_rx, Nc, Nt), de norma 1 por muestra.

    Con code_bits el codeword se acota con una sigmoide y se cuantiza a code_bits bits por
    elemento (uniforme); al entrenar se le suma ruido uniforme de +-medio escalon en lugar del
    redondeo, y al evaluar se redondea. code_bits None deja el codeword continuo.
    """

    def __init__(self, encoded_dim, Nc, Nt, n_refine_nets=5, n_pol=1, n_rx=1, code_bits=None):
        super().__init__()
        self.code_bits = code_bits
        self.encoded_dim = encoded_dim
        # Con n_pol polarizaciones, el eje espacial de longitud Nc son n_pol bloques de Nc/n_pol
        # posiciones angulares; la polarizacion pasa al eje de canales para que la convolucion no
        # cruce la costura entre bloques.
        assert Nc % n_pol == 0, f"Nc={Nc} no es divisible entre n_pol={n_pol}"
        self.n_pol = int(n_pol)
        self.n_rx = int(n_rx)
        self.Nc, self.Nt = Nc, Nt
        _na = Nc // self.n_pol
        _in_ch = 2 * self.n_rx * self.n_pol
        self.encoder = CsiEncoder(encoded_dim, _na, Nt, in_ch=_in_ch)
        self.decoder = CsiDecoder(encoded_dim, _na, Nt, n_refine_nets, in_ch=_in_ch)

    def _a_bloques(self, x):
        """(B, 2*n_rx, Nc, Nt) -> (B, 2*n_rx*n_pol, Nc/n_pol, Nt)."""
        if self.n_pol == 1:
            return x
        B, C, Nc, Nt = x.shape
        return x.reshape(B, C * self.n_pol, Nc // self.n_pol, Nt)

    def _de_bloques(self, x):
        """Inversa de `_a_bloques`."""
        if self.n_pol == 1:
            return x
        return x.reshape(x.shape[0], 2 * self.n_rx, self.Nc, self.Nt)

    def cuantiza(self, z):
        """Sigmoide y cuantizacion del codeword."""
        s = torch.sigmoid(z)
        niveles = float(2 ** self.code_bits - 1)
        if self.training:
            return s + (torch.rand_like(s) - 0.5) / niveles
        return torch.round(s * niveles) / niveles

    def latente(self, x):
        """Plegado y codificador, sin sigmoide ni cuantizacion."""
        return self.encoder(self._a_bloques(x))

    def codifica(self, x):
        """Lado del terminal: lo que viaja por el enlace de retorno."""
        z = self.latente(x)
        if self.code_bits:
            z = self.cuantiza(z)
        return z

    def decodifica(self, z):
        """Decodificador de la estacion, con la forma (B, 2*n_rx, Nc, Nt)."""
        return self._de_bloques(self.decoder(z))


class MultiTaskAE(CsiNucleo):
    """forward(x, mag) -> dict(z, csi, xy, xy_logvar)."""

    def __init__(self, encoded_dim, Nc=64, Nt=64, n_refine_nets=5, loc_hidden=(256, 128),
                 use_magnitude=True, code_bits=None, n_pol=1, n_rx=1, loc_desde="codeword"):
        super().__init__(encoded_dim, Nc, Nt, n_refine_nets, n_pol=n_pol, n_rx=n_rx,
                         code_bits=code_bits)
        self.use_magnitude = use_magnitude
        self.loc_desde = loc_desde   # el codeword o el canal reconstruido
        self.loc_head = (LocHead(encoded_dim, loc_hidden, 2, use_magnitude) if loc_desde == "codeword"
                         else LocHeadCanal(2 * n_rx, Nc, Nt, loc_hidden, use_magnitude))

    def cabezas(self, z, mag=None):
        """Las dos cabezas sobre un codeword ya cuantizado (la evaluacion con errores de bit en
        el enlace de retorno lo altera antes de llamarlas)."""
        out = {"z": z, "csi": self.decodifica(z)}
        out["xy"], out["xy_logvar"] = self.loc_head(z if self.loc_desde == "codeword" else out["csi"], mag)
        return out

    def forward(self, x, mag=None):
        return self.cabezas(self.codifica(x), mag)


def count_params(module):
    """Parametros entrenables."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def count_macs(module, *example_inputs):
    """Multiplicaciones-acumulaciones de una pasada, con ganchos en Conv2d y Linear. Las
    operaciones reales son ~2 * MACs, la metrica 'number of real-value operations' de TR 38.843
    cl. 6.1; BatchNorm y activaciones se omiten. `example_inputs` son los argumentos de forward."""
    macs = [0]

    def _prod(shape):
        n = 1
        for s in shape:
            n *= int(s)
        return n

    def hook_conv(m, inp, out):
        macs[0] += _prod(out.shape) * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def hook_lin(m, inp, out):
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
