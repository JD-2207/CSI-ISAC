"""CsiNet+ (codificador, RefineNet y decodificador), el nucleo de model.CsiNucleo."""
import torch
import torch.nn as nn


def _bloque(ci, co, k):
    """Convolucion k x k, BatchNorm y LeakyReLU de pendiente 0,3."""
    return nn.Sequential(
        nn.Conv2d(ci, co, kernel_size=k, stride=1, padding=k // 2, bias=True),
        nn.BatchNorm2d(num_features=co),
        nn.LeakyReLU(negative_slope=0.3),
    )


class Encoder(nn.Module):
    """Dos convoluciones de 7 x 7 y una capa densa. Entrada (B, in_ch, Nc, Nt), el canal; salida
    (B, encoded_dim), el codeword sin acotar. Nc es el tamano espacial ya plegado."""

    def __init__(self, encoded_dim, Nc, Nt, in_ch=2):
        super().__init__()
        self.conv_block1 = _bloque(in_ch, in_ch, 7)
        self.conv_block2 = _bloque(in_ch, in_ch, 7)
        self.fc = nn.Linear(in_features=in_ch * Nc * Nt, out_features=encoded_dim)

    def forward(self, x):
        out = self.conv_block2(self.conv_block1(x))     # (B, in_ch, Nc, Nt)
        out = torch.reshape(out, (out.shape[0], -1))
        return self.fc(out)                             # (B, encoded_dim)


class Refinenet(nn.Module):
    """Tres convoluciones (7 x 7, 5 x 5 y 3 x 3, de 32 y 64 canales internos) con salida lineal y
    conexion de salto que suma la entrada. Entrada y salida (B, in_ch, Nc, Nt)."""

    def __init__(self, in_ch=2):
        super().__init__()
        a, b = 32, 64
        self.conv1 = _bloque(in_ch, a, 7)
        self.conv2 = _bloque(a, b, 5)
        self.conv3 = nn.Sequential(
            nn.Conv2d(b, in_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(num_features=in_ch),
        )

    def forward(self, x):
        return self.conv3(self.conv2(self.conv1(x))) + x


class Decoder(nn.Module):
    """Capa densa, primer boceto con Tanh y n_refine_nets RefineNet. Entrada (B, encoded_dim);
    salida (B, in_ch, Nc, Nt) de norma de Frobenius 1 por muestra, la escala de los objetivos de
    representation.normalize."""

    def __init__(self, encoded_dim, Nc, Nt, n_refine_nets=5, in_ch=2):
        super().__init__()
        self.fc = nn.Linear(in_features=encoded_dim, out_features=in_ch * Nc * Nt)
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=7, stride=1, padding=3, bias=True),
            nn.BatchNorm2d(num_features=in_ch),
            nn.Tanh(),
        )
        self.in_ch = in_ch
        self.Nc = Nc
        self.Nt = Nt
        self.n_refine_nets = int(n_refine_nets)
        # atributos refine1, refine2, ... (no una lista): son las claves de los puntos de control
        for i in range(1, self.n_refine_nets + 1):
            setattr(self, f"refine{i}", Refinenet(in_ch))

    def forward(self, x):
        out = self.fc(x)
        out = torch.reshape(out, (out.shape[0], self.in_ch, self.Nc, self.Nt))
        out = self.conv_block1(out)
        for i in range(1, self.n_refine_nets + 1):
            out = getattr(self, f"refine{i}")(out)
        norma = torch.norm(out.reshape((out.shape[0], -1)), dim=-1, keepdim=True)
        return out / norma.reshape((norma.shape[0], 1, 1, 1))
