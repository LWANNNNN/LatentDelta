"""Count VAE and conditional latent changes with configurable input dimensions.

The response network predicts a latent change directly, conditioned on the
normal cell state and perturbation descriptors.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def lognorm(x, mask):
    """Measured-gene library normalization followed by log1p (scale 10,000)."""
    x = x * mask
    return torch.log1p(10000 * x / x.sum(-1, keepdim=True).clamp_min(1)) * mask


class VAE(nn.Module):
    def __init__(self, genes, c):
        super().__init__()
        self.c = c
        widths, latent = c['widths'], c['latent']

        def stack(dims, output=False):
            layers = []
            for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
                layers.append(nn.Linear(a, b))
                if not output or i < len(dims) - 2:
                    layers += [nn.LayerNorm(b), nn.SiLU(), nn.Dropout(c['dropout'])]
            return nn.Sequential(*layers)

        # Masks distinguish unmeasured genes from measured zero counts.
        self.enc = stack([genes * 2] + widths)
        self.mu = nn.Linear(widths[-1], latent)
        self.lv = nn.Linear(widths[-1], latent)
        self.dec = stack([latent] + widths[::-1] + [genes], output=True)
        self.theta = nn.Parameter(torch.full((genes,), 10.))

    def encode_u(self, u, mask):
        h = self.enc(torch.cat([u * mask, mask.expand_as(u)], -1))
        return self.mu(h), self.lv(h).clamp(-12, 8)

    def encode(self, x, mask):
        return self.encode_u(lognorm(x, mask), mask)

    def rates(self, z, mask):
        rates = (F.softplus(self.dec(z).float()) + 1e-8) * mask
        return rates / rates.sum(-1, keepdim=True).clamp_min(1e-8)

    def decode_u(self, z, mask):
        return torch.log1p(10000 * self.rates(z, mask))

    def relative(self, z, delta, u, mask):
        # Delta=0 gives the observed normal input exactly. This cancels the
        # decoder's normal-background reconstruction bias on unseen contexts.
        return (u + self.decode_u(z + delta, mask) - self.decode_u(z, mask)).clamp_min(0) * mask

    def loss(self, x, mask, alpha, sample=True):
        mu, lv = self.encode(x, mask)
        z = mu + (.5 * lv).exp() * torch.randn_like(mu) if sample else mu
        rate = (self.rates(z, mask) * (x * mask).sum(-1, keepdim=True)).clamp_min(1e-8)
        denominator = mask.sum(-1).clamp_min(1)
        if self.c['reconstruction'] == 'nb':
            theta = F.softplus(self.theta.float()) + 1e-4
            x = x.float() * mask
            logp = (torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1)
                    + theta * (theta.log() - (theta + rate).log())
                    + x * (rate.log() - (theta + rate).log()))
            reconstruction = -(logp * mask).sum(-1) / denominator
        else:
            reconstruction = ((self.decode_u(z, mask) - lognorm(x, mask)).square() * mask).sum(-1) / denominator
        # KL is summed over latent coordinates
        # and divided by the measured gene count, not the latent dimension.
        kl = .5 * (mu.square() + lv.exp() - 1 - lv).sum(-1) / denominator
        l1 = ((self.decode_u(mu, mask) - lognorm(x, mask)).abs() * mask).sum(-1) / denominator
        return (reconstruction + alpha * kl + self.c.get('reconstruction_l1', 0) * l1).mean(), reconstruction.mean(), kl.mean()


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class Delta(nn.Module):
    def __init__(self, c, features, refs):
        super().__init__()
        features = torch.as_tensor(features, dtype=torch.float32)
        features = features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer('features', features)
        self.register_buffer('refs', torch.as_tensor(refs, dtype=torch.long))
        self.c = c
        self.proj = nn.Sequential(nn.Linear(features.shape[1], 256), nn.SiLU(), nn.Linear(256, 128))
        self.id = nn.Embedding(len(features) + 1, 32)
        width = c['width']
        self.inp = nn.Linear(c['latent'] + 160, width)
        self.blocks = nn.Sequential(*[Residual(width) for _ in range(c['depth'])])
        self.out = nn.Linear(width, c['latent'])
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def base(self, z, target, drop=True):
        ids = target
        if self.training and drop:
            ids = torch.where(torch.rand(target.shape, device=target.device) < self.c['id_dropout'], len(self.features), target)
        emb = torch.cat([self.proj(self.features[target]), self.id(ids)], -1)
        return self.out(self.blocks(F.silu(self.inp(torch.cat([z, emb], -1)))))

    def forward(self, z, target):
        delta = self.base(z, target)
        fraction = self.c.get('common_fraction', 0)
        if fraction:
            common = torch.stack([self.base(z, torch.full_like(target, int(t)), drop=False) for t in self.refs]).mean(0)
            delta = delta - fraction * common
        return delta


def to_counts(u, normal, mask):
    """Export nonnegative expected counts, preserving each input library size."""
    y = torch.expm1(u.clamp(max=20)) * mask
    return y * (normal.sum(-1, keepdim=True) / y.sum(-1, keepdim=True).clamp_min(1e-8))


def energy(x, y):
    # Biased V-statistic: includes diagonal self-distances in both populations.
    return (2 * torch.cdist(x.float(), y.float()).mean() - torch.cdist(x.float(), x.float()).mean()
            - torch.cdist(y.float(), y.float()).mean()) / math.sqrt(x.shape[-1])


def pseudobulk(x, mask):
    s = (x * mask).sum(0)
    return torch.log1p(50000 * s / s.sum().clamp_min(1e-8))


def normalized(x, mask):
    x = x * mask
    return 1e6 * x / x.sum(-1, keepdim=True).clamp_min(1e-8)
