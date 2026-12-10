import math

import torch
from torch import nn
import torch.nn.functional as F


def ramp(p: float, theta: float = 10.0) -> float:
    return 2.0 / (1.0 + math.exp(-theta * p)) - 1.0


def ld_loss(probs_t: torch.Tensor) -> torch.Tensor:
    return ((probs_t - 0.5) ** 2).sum(dim=1).mean()


def _svt(x: torch.Tensor, tau: float) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    return u @ torch.diag(torch.clamp(s - tau, min=0.0)) @ vh


def _shrink(x: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.sign(x) * torch.clamp(x.abs() - tau, min=0.0)


@torch.no_grad()
def solve_low_rank(xs: torch.Tensor, xt: torch.Tensor, lam: float, mu: float = 1e-2,
                   mu_max: float = 1e6, rho: float = 1.1, tol: float = 1e-6,
                   max_iter: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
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
        j = _svt(z + y2 / mu, 1.0 / mu)
        z = torch.linalg.solve(eye + xtx, xs.T @ (xt - e) + j + (xs.T @ y1 - y2) / mu)
        e = _shrink(xt - xs @ z + y1 / mu, lam / mu)
        r1 = xt - xs @ z - e
        r2 = z - j
        y1 = y1 + mu * r1
        y2 = y2 + mu * r2
        mu = min(rho * mu, mu_max)
        if max(r1.abs().max(), r2.abs().max()) < tol:
            break
    return z.float(), e.float()


def low_rank_loss(f_s: torch.Tensor, f_t: torch.Tensor, lam: float) -> torch.Tensor:
    xs = F.normalize(f_s, dim=1).T
    xt = F.normalize(f_t, dim=1).T
    z, _ = solve_low_rank(xs.detach(), xt.detach(), lam)
    e = xt - xs @ z
    nuclear = torch.linalg.matrix_norm(z, ord="nuc")
    return (nuclear + lam * e.abs().sum()) / f_t.shape[0]


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, alpha)


class DomainDiscriminator(nn.Module):
    def __init__(self, in_dim: int = 2048, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, 1),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f).squeeze(1)


def domain_loss(discriminator: nn.Module, f_s: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
    logits = torch.cat([discriminator(f_s), discriminator(f_t)])
    labels = torch.cat([torch.ones(len(f_s)), torch.zeros(len(f_t))]).to(logits.device)
    return F.binary_cross_entropy_with_logits(logits, labels)


@torch.no_grad()
def source_weights(f_s: torch.Tensor, discriminator: nn.Module) -> torch.Tensor:
    p_source = torch.sigmoid(discriminator(f_s))
    w = 1.0 - p_source
    return w / w.mean().clamp_min(1e-8)


def weighted_ce(logits_s: torch.Tensor, y_s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (w * F.cross_entropy(logits_s, y_s, reduction="none")).mean()


def coral_loss(f_s: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
    d = f_s.shape[1]

    def cov(f):
        fc = f - f.mean(dim=0, keepdim=True)
        return fc.T @ fc / (f.shape[0] - 1)

    return ((cov(f_s) - cov(f_t)) ** 2).sum() / (4 * d * d)
