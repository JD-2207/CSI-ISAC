"""Perdidas del entrenamiento conjunto: NMSE de la reconstruccion, MSE y NLL gaussiana de la
posicion y el reparto entre las dos (peso fijo o incertidumbre homocedastica)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def nmse_per_sample(pred, target):
    """NMSE de Frobenius por muestra, (B,). pred/target: (B, 2*n_rx, Nc, Nt), parte real e
    imaginaria en el eje de canales. El suelo de 1e-4 en el denominador acota los objetivos casi
    nulos."""
    err = ((pred - target) ** 2).sum(dim=(1, 2, 3))
    sig = (target ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-4)
    return err / sig


def gaussian_nll(mean, logvar, target):
    """NLL gaussiana diagonal, media sobre lote y coordenadas (Kendall y Gal, NeurIPS 2017):
    0,5 * media_d [ logvar_d + (obj_d - media_d)^2 / exp(logvar_d) ], sin la constante."""
    inv_var = torch.exp(-logvar)
    return 0.5 * (logvar + (target - mean) ** 2 * inv_var).mean()


def escala_sigma_de(loc_loss):
    """Factor de exp(logvar/2) a la desviacion tipica por coordenada; 1 con la gaussiana."""
    return 1.0


def _pares(x, mask):
    """Multiestacion: (B, n_gnb, ...) -> los pares (terminal, estacion) alcanzados, (n, ...), los
    unicos con canal. Con una estacion (mask None), x tal cual."""
    if mask is None:
        return x
    return x.reshape(-1, *x.shape[2:])[mask.reshape(-1)]


def perdida_rec(csi, tgt, mask=None):
    """NMSE media de la reconstruccion, sobre los pares alcanzados en el multiestacion."""
    return nmse_per_sample(_pares(csi, mask), _pares(tgt, mask)).mean()


def perdida_loc(out, xy):
    """(l_loc, l_sigma). l_loc, la MSE de la media, entra en el reparto con la reconstruccion;
    l_sigma, la NLL gaussiana con la media desconectada del grafo, ajusta solo la cabeza de sigma
    y se suma aparte."""
    m = out["xy"]
    return F.mse_loss(m, xy), gaussian_nll(m.detach(), out["xy_logvar"], xy)


class UncertaintyWeighting(nn.Module):
    """Reparto por incertidumbre homocedastica de Kendall et al. (CVPR 2018), con una
    log-varianza aprendida por tarea.

    total = suma_i [ 0,5 exp(-s_i) L_i + 0,5 s_i ], s_i = log sigma_i^2, iniciada en 0.
    """

    def __init__(self, n_tasks=2):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        total = 0.0
        for i, l in enumerate(losses):
            total = total + 0.5 * torch.exp(-self.log_var[i]) * l + 0.5 * self.log_var[i]
        return total

    def weights(self):
        return [float(torch.exp(-0.5 * s)) for s in self.log_var.detach()]

    def effective_weights(self):
        """Factor que multiplica a cada perdida en forward, 0,5 exp(-s_i)."""
        return [float(0.5 * torch.exp(-s)) for s in self.log_var.detach()]


class PesosFijos(nn.Module):
    """total = L_rec + peso_loc * L_loc, sin parametros que aprender."""

    def __init__(self, peso_loc=1.0):
        super().__init__()
        self.peso_loc = float(peso_loc)

    def forward(self, losses):
        return losses[0] + self.peso_loc * losses[1]

    def weights(self):
        return [1.0, self.peso_loc]

    def effective_weights(self):
        return [1.0, self.peso_loc]


def reparto_de(reparto, peso_loc=1.0):
    """El modulo que combina las dos perdidas: "incertidumbre" o "fijo" (con peso_loc)."""
    if reparto == "incertidumbre":
        return UncertaintyWeighting(2)
    if reparto == "fijo":
        return PesosFijos(peso_loc)
    raise ValueError(f"reparto {reparto!r}")
