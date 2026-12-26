"""Two networks that map a stem-centred view of the cloud to curves over height.

BarkNet reads the unrolled bark (height x azimuth, distance shells as channels);
BranchNet reads radial half-planes (height x distance, one image per azimuth
sector) and follows branches back to the stem. Both end in the same
one-dimensional network with a receptive field of several metres.

Outputs per 1 cm of height:
  dens   logit of the label density (probability that a whorl label lies in the bin)
  below  logit of "this height is not above the highest labelled whorl"
  start  logit of "this height is not below the lowest labelled whorl"
  rad    correction of the stem radius in cm (helps training, not used afterwards)
  hit    logit of "a label lies within 5 cm" (helps training, not used afterwards)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(min(8, c // 8), c)


class Circ2d(nn.Module):
    """3x3 convolution, circular in azimuth (last axis) if circ, dilated in height."""

    def __init__(self, a, b, dil=1, circ=True, groups=1):
        super().__init__()
        self.c = nn.Conv2d(a, b, 3, padding=0, dilation=(dil, 1), groups=groups, bias=False)
        self.d, self.circ = dil, circ

    def forward(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode="circular") if self.circ else F.pad(x, (1, 1, 0, 0))
        return self.c(F.pad(x, (0, 0, self.d, self.d)))


class Res2d(nn.Module):
    def __init__(self, c, dil=1, circ=True):
        super().__init__()
        self.n1, self.c1 = gn(c), Circ2d(c, c, dil, circ)
        self.n2, self.c2 = gn(c), Circ2d(c, c, 1, circ)

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        return x + self.c2(F.gelu(self.n2(h)))


class Res1d(nn.Module):
    def __init__(self, c, dil, drop=0.1):
        super().__init__()
        self.n1, self.c1 = gn(c), nn.Conv1d(c, c, 3, padding=dil, dilation=dil)
        self.n2, self.c2 = gn(c), nn.Conv1d(c, c, 3, padding=1)
        self.dr = nn.Dropout(drop)

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        return x + self.c2(self.dr(F.gelu(self.n2(h))))


class Seq(nn.Module):
    """Context along the stem and the output heads."""

    def __init__(self, cin, c=160, nctx=7, drop=0.15, nsrc=3):
        super().__init__()
        self.ctx = nn.Conv1d(nctx, 32, 1)
        self.src = nn.Embedding(nsrc, 32)
        self.inp = nn.Conv1d(cin + 32 + 32, c, 1)
        self.b1 = nn.ModuleList([Res1d(c, d, drop) for d in (1, 2, 4, 8)])
        self.down = nn.Conv1d(c, c, 4, stride=4)
        self.b2 = nn.ModuleList([Res1d(c, d, drop) for d in (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)])
        self.up = nn.ConvTranspose1d(c, c, 4, stride=4)
        self.b3 = nn.ModuleList([Res1d(c, d, drop) for d in (1, 2, 4)])
        self.out = nn.Sequential(gn(c), nn.GELU(), nn.Conv1d(c, 5, 1))
        nn.init.zeros_(self.out[-1].weight)
        with torch.no_grad():
            self.out[-1].bias.copy_(torch.tensor([-3.7, 1.0, 1.0, 0.0, -1.0]))

    def forward(self, f, ctx, src):
        n = f.shape[-1]
        e = self.src(src)[:, :, None].expand(-1, -1, n)
        x = self.inp(torch.cat([f, self.ctx(ctx), e], 1))
        for b in self.b1:
            x = b(x)
        p = (-n) % 4
        y = self.down(F.pad(x, (0, p)))
        for b in self.b2:
            y = b(y)
        x = x + self.up(y)[..., :n]
        for b in self.b3:
            x = b(x)
        return self.out(x)


class BarkNet(nn.Module):
    view = "bark"

    def __init__(self, cin=31, w=48, c=160, drop=0.15):
        super().__init__()
        self.s1 = nn.Sequential(Circ2d(cin, w), Res2d(w), Res2d(w))
        self.d1 = nn.Conv2d(w, w * 2, (1, 2), stride=(1, 2))
        self.s2 = nn.Sequential(Res2d(w * 2, 2), Res2d(w * 2, 4))
        self.d2 = nn.Conv2d(w * 2, w * 3, (1, 2), stride=(1, 2))
        self.s3 = nn.Sequential(Res2d(w * 3, 2), Res2d(w * 3, 8), Res2d(w * 3, 1))
        self.seq = Seq(w * 6, c, drop=drop)

    def features(self, x):
        x = self.s3(self.d2(self.s2(self.d1(self.s1(x["bark"])))))
        return torch.cat([x.mean(-1), x.amax(-1)], 1)

    def forward(self, x):
        return self.seq(self.features(x), x["ctx"], x["src"])


class BranchNet(nn.Module):
    view = "branch"

    def __init__(self, cin=4, w=40, c=160, drop=0.15):
        super().__init__()
        self.s1 = nn.Sequential(Circ2d(cin + 1, w, circ=False), Res2d(w, circ=False), Res2d(w, 2, circ=False))
        self.d1 = nn.Conv2d(w, w * 2, (1, 2), stride=(1, 2))
        self.s2 = nn.Sequential(Res2d(w * 2, 1, circ=False), Res2d(w * 2, 4, circ=False))
        self.d2 = nn.Conv2d(w * 2, w * 3, (1, 2), stride=(1, 2))
        self.s3 = nn.Sequential(Res2d(w * 3, 1, circ=False), Res2d(w * 3, 4, circ=False))
        self.att = nn.Conv2d(w * 3, 1, 1)
        self.mix = nn.Sequential(Circ2d(w * 6, w * 4), nn.GELU(), Circ2d(w * 4, w * 4))
        self.up = nn.ConvTranspose1d(w * 8, w * 5, 2, stride=2)
        self.seq = Seq(w * 5, c, drop=drop)

    def features(self, x):
        v = x["branch"]
        B, C, T, Z, R = v.shape
        rr = torch.linspace(0, 1, R, device=v.device).view(1, 1, 1, R).expand(B * T, 1, Z, R)
        v = torch.cat([v.transpose(1, 2).reshape(B * T, C, Z, R), rr], 1)
        v = self.s3(self.d2(self.s2(self.d1(self.s1(v)))))
        a = self.att(v).softmax(-1)
        v = torch.cat([(v * a).sum(-1), v.amax(-1)], 1)  # B*T, C, Z
        v = v.view(B, T, -1, Z).permute(0, 2, 3, 1)  # B, C, Z, T
        v = self.mix(v)
        v = torch.cat([v.mean(-1), v.amax(-1)], 1)
        return self.up(v)

    def forward(self, x):
        f = self.features(x)
        n = x["ctx"].shape[-1]
        return self.seq(f[..., :n], x["ctx"], x["src"])


NETS = {"bark": BarkNet, "branch": BranchNet}
VIEWS = {"bark": ("bark",), "branch": ("branch",)}
