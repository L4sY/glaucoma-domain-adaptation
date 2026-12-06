"""Pérdidas de adaptación de dominio (rol C).

- Ld: regularización de la salida en el objetivo.
- Llr: pérdida de bajo rango (norma nuclear de Z + norma L1 de E).
- Ponderación de la fuente.
- Deep CORAL.
- Capa de inversión de gradiente y discriminador de dominio (DANN).
- Rampa de los pesos de adaptación: 2 / (1 + exp(-10 p)) - 1.

Las ecuaciones de GDA siguen la numeración de Madadi, Abu-Serhan y Yousefi (2024),
"Domain Adaptation-Based Deep Learning Model for Forecasting and Diagnosis of Glaucoma Disease",
Biomedical Signal Processing and Control 92:106061. Donde el artículo no especifica un detalle,
la decisión tomada se indica con "Decisión propia" en el docstring correspondiente.

Notación: las features se pasan como tensores [B, d] (una fila por imagen). En las ecuaciones
del artículo las muestras van en columnas, X = f.T, de tamaño [d, B].
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------
# Rampa de los pesos de adaptación
# ----------------------------------------------------------------------------------------------
def ramp(p: float, theta: float = 10.0) -> float:
    """lambda(p) = 2 / (1 + exp(-theta p)) - 1, con p en [0, 1] la fracción de entrenamiento hecha.

    Vale 0 al principio y se acerca a 1 al final. Al principio las features todavía no distinguen
    glaucoma, así que alinear los dominios con fuerza solo añadiría ruido; la rampa deja que
    primero domine la clasificación. Es la rampa de DANN (Ganin et al., 2016). El artículo de GDA
    la imprime como 2/exp(-theta i) - 1, que no está acotada; se usa la forma estándar.
    """
    return 2.0 / (1.0 + math.exp(-theta * p)) - 1.0


# ----------------------------------------------------------------------------------------------
# GDA: Ld (ecuación 2)
# ----------------------------------------------------------------------------------------------
def ld_loss(probs_t: torch.Tensor) -> torch.Tensor:
    """Ld = sum_i || S(x_t^i) - 1/2 ||_2^2   (ecuación 2), promediada en el lote.

    probs_t: probabilidades softmax del clasificador en imágenes objetivo, [B, C].
    Penaliza que las predicciones en GAMMA se alejen de 1/2, es decir, que el clasificador,
    entrenado solo con GLEAM, sea demasiado confiado en un dominio que no conoce.
    Decisión propia: media sobre el lote en lugar de suma, para que no dependa del tamaño de lote.
    """
    return ((probs_t - 0.5) ** 2).sum(dim=1).mean()


# ----------------------------------------------------------------------------------------------
# GDA: Llr (ecuaciones 3 a 11)
# ----------------------------------------------------------------------------------------------
def _svt(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Umbralización de valores singulares (ecuación 8): U · max(S - tau, 0) · V^T."""
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    return u @ torch.diag(torch.clamp(s - tau, min=0.0)) @ vh


def _shrink(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Umbralización suave elemento a elemento (ecuaciones 9-10): sign(x) · max(|x| - tau, 0)."""
    return torch.sign(x) * torch.clamp(x.abs() - tau, min=0.0)


@torch.no_grad()
def solve_low_rank(xs: torch.Tensor, xt: torch.Tensor, lam: float, mu: float = 1e-2,
                   mu_max: float = 1e6, rho: float = 1.1, tol: float = 1e-6,
                   max_iter: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    """Resuelve min ||Z||_* + lam ||E||_1  s.a.  Xt = Xs Z + E   (ecuaciones 3-4) por ALM.

    xs: [d, ns] y xt: [d, nt], muestras en columnas. Devuelve (Z [ns, nt], E [d, nt]).
    Cada imagen objetivo se intenta escribir como combinación de pocas imágenes fuente "en
    común" (Z de bajo rango), y lo que no se puede explicar va a E (dispersa, norma L1).

    Algoritmo de multiplicadores de Lagrange aumentado inexacto para LRR (Liu et al., 2013),
    que es el que siguen las ecuaciones 5-11 del artículo, con la variable auxiliar J = Z.
    Decisión propia: mu inicial y mu_max, que el artículo no da (rho = 1,1 y tol = 1e-6 sí).
    """
    xs, xt = xs.double(), xt.double()
    d, ns = xs.shape
    nt = xt.shape[1]
    z = torch.zeros(ns, nt, dtype=xs.dtype, device=xs.device)
    j = torch.zeros_like(z)
    e = torch.zeros(d, nt, dtype=xs.dtype, device=xs.device)
    y1 = torch.zeros_like(e)
    y2 = torch.zeros_like(z)
    xtx = xs.T @ xs
    eye = torch.eye(ns, dtype=xs.dtype, device=xs.device)
    for _ in range(max_iter):
        j = _svt(z + y2 / mu, 1.0 / mu)                                           # ecuación 8
        z = torch.linalg.solve(eye + xtx, xs.T @ (xt - e) + j + (xs.T @ y1 - y2) / mu)  # ec. 6-7
        e = _shrink(xt - xs @ z + y1 / mu, lam / mu)                              # ec. 9-10
        r1 = xt - xs @ z - e
        r2 = z - j
        y1 = y1 + mu * r1                                                         # ecuación 11
        y2 = y2 + mu * r2
        mu = min(rho * mu, mu_max)
        if max(r1.abs().max(), r2.abs().max()) < tol:
            break
    return z.float(), e.float()


def low_rank_loss(f_s: torch.Tensor, f_t: torch.Tensor, lam: float) -> torch.Tensor:
    """Llr = ||Z||_* + lam ||E||_1  con  X_t = X_s Z + E   (ecuaciones 3-4).

    f_s: [Bs, d] y f_t: [Bt, d], features de fuente y objetivo (salida de F en GDA).
    Es pequeña cuando las features objetivo se pueden reconstruir con pocas combinaciones de
    las features fuente, es decir, cuando los dos dominios ocupan el mismo subespacio.

    Decisión propia (el artículo no explica cómo se propaga el gradiente a la red): optimización
    alterna. Primero se resuelve Z con la red fija (ALM, sin gradiente); después, con Z fija, el
    residuo E = X_t - X_s Z sí depende de la red y su gradiente acerca las features objetivo al
    subespacio de las fuente. Las features se normalizan a norma 1 para que lam no dependa de
    su escala, y el resultado se divide por el número de imágenes objetivo.
    """
    xs = F.normalize(f_s, dim=1).T
    xt = F.normalize(f_t, dim=1).T
    z, _ = solve_low_rank(xs.detach(), xt.detach(), lam)
    e = xt - xs @ z                                    # depende de la red a través de xs y xt
    nuclear = torch.linalg.matrix_norm(z, ord="nuc")   # constante respecto a la red
    return (nuclear + lam * e.abs().sum()) / f_t.shape[0]


# ----------------------------------------------------------------------------------------------
# Discriminador de dominio, inversión de gradiente (DANN) y ponderación de la fuente (GDA)
# ----------------------------------------------------------------------------------------------
class GradReverse(torch.autograd.Function):
    """Capa de inversión de gradiente (Ganin y Lempitsky, 2015).

    Hacia delante es la identidad; hacia atrás multiplica el gradiente por -alpha. El
    discriminador aprende a distinguir GLEAM de GAMMA y, a la vez, el extractor de features
    recibe el gradiente contrario: aprende features con las que el discriminador falla, es
    decir, features que no delatan el dominio.
    """

    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Atajo para GradReverse.apply(x, alpha)."""
    return GradReverse.apply(x, alpha)


class DomainDiscriminator(nn.Module):
    """Clasificador de dominio sobre features: logit de que la imagen venga de la fuente (GLEAM).

    Decisión propia: un único discriminador compartido entre DANN y la ponderación de GDA,
    porque el artículo de GDA no describe cómo obtiene p(fuente). MLP de dos capas como en DANN.
    """

    def __init__(self, in_dim: int = 2048, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, 1),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f).squeeze(1)


def domain_loss(discriminator: nn.Module, f_s: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
    """Entropía cruzada binaria del discriminador: fuente = 1, objetivo = 0.
    Para DANN se le pasan las features tras grad_reverse; para entrenar el discriminador de la
    ponderación de GDA, las features con .detach() para que no modifique la red."""
    logits = torch.cat([discriminator(f_s), discriminator(f_t)])
    labels = torch.cat([torch.ones(len(f_s)), torch.zeros(len(f_t))]).to(logits.device)
    return F.binary_cross_entropy_with_logits(logits, labels)


@torch.no_grad()
def source_weights(f_s: torch.Tensor, discriminator: nn.Module) -> torch.Tensor:
    """Pesos por imagen fuente: w = 1 - p(fuente), normalizados a media 1 (ecuación 12).

    Una imagen de GLEAM que el discriminador reconoce sin dudas como GLEAM (p cerca de 1) se
    parece poco a GAMMA y pesa poco; una que podría pasar por GAMMA pesa más. Así la
    clasificación se apoya sobre todo en las imágenes fuente más parecidas al objetivo.
    Se devuelven sin gradiente: son pesos, no algo que la red deba optimizar.
    """
    p_source = torch.sigmoid(discriminator(f_s))
    w = 1.0 - p_source
    return w / w.mean().clamp_min(1e-8)


def weighted_ce(logits_s: torch.Tensor, y_s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Lw = W × Lc   (ecuación 13): entropía cruzada por imagen multiplicada por su peso."""
    return (w * F.cross_entropy(logits_s, y_s, reduction="none")).mean()


# ----------------------------------------------------------------------------------------------
# Deep CORAL
# ----------------------------------------------------------------------------------------------
def coral_loss(f_s: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
    """L_CORAL = ||C_s - C_t||_F^2 / (4 d^2)   (Sun y Saenko, 2016).

    C_s y C_t son las matrices de covarianza [d, d] de las features de cada dominio. Alinear las
    covarianzas obliga a que las features varíen "de la misma forma" en GLEAM y en GAMMA.
    """
    d = f_s.shape[1]

    def cov(f):
        fc = f - f.mean(dim=0, keepdim=True)
        return fc.T @ fc / (f.shape[0] - 1)

    return ((cov(f_s) - cov(f_t)) ** 2).sum() / (4 * d * d)
