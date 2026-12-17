"""Adversarial generation with ART in [0,1] pixel space (clip_values=(0,1))."""
import numpy as np
import torch
import torch.nn as nn
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import (FastGradientMethod, ProjectedGradientDescent, DeepFool,
                                 SquareAttack, CarliniLInfMethod, CarliniL2Method)


MEAN_ = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD_ = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def art_classifier(model, n_classes, device):
    model = model.to(device).eval()
    return PyTorchClassifier(model=model, loss=nn.CrossEntropyLoss(),
                             input_shape=(3, 224, 224), nb_classes=n_classes,
                             clip_values=(0.0, 1.0), device_type="gpu" if device.type == "cuda" else "cpu")


class _FromNormalized(nn.Module):
    """Takes ImageNet-normalised input z and feeds the pixel-space model x = z*std + mean."""
    def __init__(self, model):
        super().__init__(); self.model = model
        self.register_buffer("m", torch.from_numpy(MEAN_)[None]); self.register_buffer("s", torch.from_numpy(STD_)[None])

    def forward(self, z):
        return self.model(z * self.s + self.m)


class NormalizedSpaceAttack:
    """Runs an ART attack in ImageNet-normalised space, exactly as the original pipeline did
    (eps = 0.03 etc. in normalised units), but with the TRUE per-channel image bounds
    [(0-mean)/std, (1-mean)/std] instead of the clip to [-2.5, 2.5] (Reviewer 2, comment 5).
    Input/output are [0,1] pixels; in pixel units the budget is eps*std per channel (~eps*0.226)."""
    def __init__(self, ctor, model, n_classes, device, **kw):
        lo = np.broadcast_to((0 - MEAN_) / STD_, (3, 224, 224)).astype(np.float32).copy()
        hi = np.broadcast_to((1 - MEAN_) / STD_, (3, 224, 224)).astype(np.float32).copy()
        clf = PyTorchClassifier(model=_FromNormalized(model).to(device).eval(), loss=nn.CrossEntropyLoss(),
                                input_shape=(3, 224, 224), nb_classes=n_classes, clip_values=(lo, hi),
                                device_type="gpu" if device.type == "cuda" else "cpu")
        self.atk = ctor(clf, **kw)

    def generate(self, x, y=None):
        z = (x - MEAN_) / STD_
        za = self.atk.generate(z.astype(np.float32))
        return np.clip(za * STD_ + MEAN_, 0, 1).astype(np.float32)


class DeepFoolTorch:
    """DeepFool (Moosavi-Dezfooli et al., CVPR 2016), L2, multi-class, in [0,1] pixel space.
    Overshoot is applied at every step as in the original algorithm, so an image stops as
    soon as its label flips (ART applies it only after the loop, which makes CPU runs stall).
    Candidate classes: the `nb_candidates` most likely classes of the clean image."""
    def __init__(self, model, max_iter=50, overshoot=0.02, nb_candidates=5, batch_size=4):
        self.model, self.max_iter, self.overshoot = model, max_iter, overshoot
        self.k, self.bs = nb_candidates, batch_size

    def _one_batch(self, x):
        dev = next(self.model.parameters()).device
        x0 = torch.from_numpy(x).to(dev)
        with torch.no_grad():
            logits0 = self.model(x0)
        cand = logits0.topk(self.k, 1).indices          # [n, k]; column 0 = original label
        orig = cand[:, 0]
        r_tot = torch.zeros_like(x0)
        active = torch.ones(len(x0), dtype=torch.bool, device=dev)
        for _ in range(self.max_iter):
            if not active.any():
                break
            idx = active.nonzero().squeeze(1)
            xi = (x0[idx] + (1 + self.overshoot) * r_tot[idx]).clamp(0, 1).requires_grad_(True)
            out = self.model(xi)
            if (out.argmax(1) != orig[idx]).all():
                active[idx] = False
                break
            f0 = out.gather(1, orig[idx, None]).squeeze(1)
            g0 = torch.autograd.grad(f0.sum(), xi, retain_graph=True)[0]
            best_d = torch.full((len(idx),), float("inf"), device=dev)
            best_w = torch.zeros_like(g0)
            for j in range(1, self.k):
                fk = out.gather(1, cand[idx, j:j + 1]).squeeze(1)
                gk = torch.autograd.grad(fk.sum(), xi, retain_graph=j < self.k - 1)[0]
                w = gk - g0
                fdiff = (fk - f0).detach()
                wn = w.flatten(1).norm(dim=1) + 1e-8
                d = fdiff.abs() / wn
                better = d < best_d
                best_d = torch.where(better, d, best_d)
                best_w[better] = w[better]
            wn = best_w.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8
            r_i = (best_d.view(-1, 1, 1, 1) + 1e-4) * best_w / wn
            still = out.argmax(1) == orig[idx]
            r_tot[idx[still]] += r_i[still].detach()
            active[idx[~still]] = False
        return (x0 + (1 + self.overshoot) * r_tot).clamp(0, 1).detach().cpu().numpy()

    def generate(self, x, y=None):
        return np.concatenate([self._one_batch(x[i:i + self.bs]) for i in range(0, len(x), self.bs)])


class CWL2Torch:
    """Carlini & Wagner (IEEE S&P 2017) L2 attack, untargeted, kappa = 0, tanh change of
    variables, Adam, binary search over the constant c. Pixel space [0,1]."""
    def __init__(self, model, max_iter=100, search_steps=3, lr=0.01, c_init=0.1, batch_size=8):
        self.model, self.max_iter, self.steps = model, max_iter, search_steps
        self.lr, self.c_init, self.bs = lr, c_init, batch_size

    def _one_batch(self, x):
        dev = next(self.model.parameters()).device
        x0 = torch.from_numpy(x).to(dev)
        n = len(x0)
        with torch.no_grad():
            y = self.model(x0).argmax(1)
        w0 = torch.atanh((x0 * 2 - 1).clamp(-1 + 1e-6, 1 - 1e-6))
        lo = torch.zeros(n, device=dev); hi = torch.full((n,), 1e10, device=dev)
        c = torch.full((n,), self.c_init, device=dev)
        best_l2 = torch.full((n,), float("inf"), device=dev); best = x0.clone()
        onehot = torch.nn.functional.one_hot(y, self.model.head.out_features).bool()
        for _ in range(self.steps):
            w = w0.clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=self.lr)
            succ = torch.zeros(n, dtype=torch.bool, device=dev)
            prev = float("inf")
            for it in range(self.max_iter):
                xa = (torch.tanh(w) + 1) / 2
                z = self.model(xa)
                real = z[onehot]
                other = z.masked_fill(onehot, -1e9).max(1).values
                f = (real - other).clamp(min=0)
                l2 = ((xa - x0) ** 2).flatten(1).sum(1)
                loss = (l2 + c * f).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                # early abort as in the reference implementation of Carlini & Wagner
                if it % max(1, self.max_iter // 10) == 0:
                    if loss.item() > prev * 0.9999:
                        break
                    prev = loss.item()
                with torch.no_grad():
                    ok = z.argmax(1) != y
                    imp = ok & (l2 < best_l2)
                    best_l2[imp] = l2[imp]; best[imp] = xa[imp].detach()
                    succ |= ok
            hi = torch.where(succ, torch.minimum(hi, c), hi)
            lo = torch.where(succ, lo, torch.maximum(lo, c))
            c = torch.where(hi < 1e9, (lo + hi) / 2, c * 10)
        return best.cpu().numpy()

    def generate(self, x, y=None):
        return np.concatenate([self._one_batch(x[i:i + self.bs]) for i in range(0, len(x), self.bs)])


def make_attack(name, clf, prof, model=None, device=None):
    bs = prof.attack_batch
    if getattr(prof, "eps_space", "pixel") == "normalized" and name in ("fgsm", "pgd", "squareattack"):
        dev = device or torch.device("cpu")
        if name == "fgsm":
            return NormalizedSpaceAttack(FastGradientMethod, model, prof.n_classes, dev, eps=prof.eps, batch_size=8)
        if name == "pgd":
            return NormalizedSpaceAttack(ProjectedGradientDescent, model, prof.n_classes, dev, eps=prof.eps,
                                         eps_step=prof.eps / 5, max_iter=prof.pgd_iters, batch_size=8, verbose=False)
        return NormalizedSpaceAttack(SquareAttack, model, prof.n_classes, dev, norm=np.inf, eps=prof.square_eps,
                                     max_iter=prof.square_iters, batch_size=bs, verbose=False)
    if name == "fgsm":
        return FastGradientMethod(clf, eps=prof.eps, batch_size=8)
    if name == "pgd":
        return ProjectedGradientDescent(clf, eps=prof.eps, eps_step=prof.eps / 5,
                                        max_iter=prof.pgd_iters, batch_size=8, verbose=False)
    if name == "deepfool":
        return DeepFoolTorch(clf.model, max_iter=prof.deepfool_iters, overshoot=0.02,
                             nb_candidates=5, batch_size=bs)
    if name == "squareattack":
        return SquareAttack(clf, norm=np.inf, eps=prof.square_eps, max_iter=prof.square_iters,
                            batch_size=bs, verbose=False)
    if name == "cw":
        # ART's CarliniLInfMethod runs (tau loop ~53) x (const loop ~21) x max_iter gradient
        # steps PER IMAGE -> days on CPU. We use the standard C&W-L2 attack (Carlini & Wagner 2017)
        # with a bounded binary search; the L_inf variant stays available via cw_norm="linf".
        if prof.cw_norm == "linf":
            return CarliniLInfMethod(clf, max_iter=prof.cw_iters, initial_const=0.1, largest_const=10.0,
                                     decrease_factor=0.5, batch_size=1, verbose=False)
        return CWL2Torch(clf.model, max_iter=prof.cw_iters, search_steps=prof.cw_search_steps,
                         lr=0.01, c_init=0.1, batch_size=8)
    raise ValueError(name)


def perturbation_stats(x, x_adv, pred_clean, pred_adv, y):
    d = (x_adv - x).reshape(len(x), -1)
    return dict(linf=np.abs(d).max(1), l2=np.linalg.norm(d, axis=1),
                flipped=(pred_adv != pred_clean), wrong=(pred_adv != y))
