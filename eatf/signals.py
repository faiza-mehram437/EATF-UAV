"""The four confidence signals (Eqs. 1,3,4,5), fusion (Eq. 6) and extra baselines."""
import numpy as np
import torch
import shap
from sklearn.ensemble import IsolationForest
from sklearn.covariance import LedoitWolf


def make_windows(feats, T, stride=1):
    """Windows of T consecutive frames of ONE group (clip / split); never crosses groups."""
    idx = np.arange(0, len(feats) - T + 1, stride)
    return np.stack([feats[i:i + T] for i in idx]).astype(np.float32)


def windows_for(feats, groups, T):
    """groups: list of index arrays (one per clip). Returns windows and a mask that marks
    non-overlapping windows (start offset % T == 0 inside their clip)."""
    W, M = [], []
    for g in groups:
        if len(g) < T:
            continue
        w = make_windows(feats[g], T)
        W.append(w); M.append(np.arange(len(w)) % T == 0)
    return np.concatenate(W), np.concatenate(M)


def spatial_raw(seqs):                      # mean ||F||_2 over the window
    return np.linalg.norm(seqs, axis=2).mean(1)


@torch.no_grad()
def temporal_clean_prob(model, seqs, device, bs=128, shuffle_time=False, rng=None):
    model.eval()
    out = []
    for i in range(0, len(seqs), bs):
        x = torch.from_numpy(seqs[i:i + bs]).to(device)
        if shuffle_time:
            x = x[:, torch.from_numpy(rng.permutation(x.shape[1])).to(device)]
        out.append(torch.softmax(model(x), 1)[:, 0].cpu().numpy())
    return np.concatenate(out)


def shap_attr(model, background, seqs, device, nsamples, bs=16):
    """|Phi| averaged over classes -> (N, T, D)."""
    model.eval()
    # cuDNN RNN backward needs train mode on GPU; on CPU eval is fine.
    expl = shap.GradientExplainer(model, torch.from_numpy(background).to(device))
    outs = []
    for i in range(0, len(seqs), bs):
        x = torch.from_numpy(seqs[i:i + bs]).to(device)
        sv = expl.shap_values(x, nsamples=nsamples)
        sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)   # (n,T,D,C)
        if sv.ndim == 3:
            sv = sv[..., None]
        outs.append(np.abs(sv).mean(-1).astype(np.float32))
    return np.concatenate(outs)


def explain_scalar(attr):                   # Eq. (4): mean |Phi| over T, D, C
    return attr.reshape(len(attr), -1).mean(1)


def fit_isolation_forest(attr_clean, n_estimators, seed):
    iso = IsolationForest(n_estimators=n_estimators, contamination="auto",
                          random_state=seed, n_jobs=-1)
    iso.fit(attr_clean.reshape(len(attr_clean), -1))
    return iso


def if_raw(iso, attr):                      # higher = more anomalous
    return -iso.score_samples(attr.reshape(len(attr), -1))


class MinMax:
    """Range fixed on the calibration set only; clips to [0,1] elsewhere."""
    def fit(self, v):
        self.lo, self.hi = float(np.min(v)), float(np.max(v))
        return self

    def __call__(self, v):
        return np.clip((v - self.lo) / (self.hi - self.lo + 1e-12), 0.0, 1.0)


class LID:
    """Baseline (Ma et al., ICLR 2018), single-layer version: local intrinsic dimensionality
    of the window-mean ResNet50 feature w.r.t. clean training windows (maximum-likelihood
    estimator with k nearest neighbours)."""
    def __init__(self, k=20, n_ref=1000, seed=0):
        self.k, self.n_ref, self.seed = k, n_ref, seed

    def fit(self, seqs_clean):
        m = seqs_clean.mean(1)
        rng = np.random.RandomState(self.seed)
        self.ref = m[rng.permutation(len(m))[:self.n_ref]]
        return self

    def raw(self, seqs):
        from scipy.spatial.distance import cdist
        q = seqs.mean(1)
        d = np.concatenate([cdist(q[i:i + 256], self.ref) for i in range(0, len(q), 256)]) + 1e-12
        d = np.sort(d, 1)[:, :self.k]       # chunked: never holds more than 256 x n_ref distances
        return -1.0 / (np.log(d / d[:, -1:]).mean(1) - 1e-12)


class Mahalanobis:
    """Baseline: Mahalanobis distance of window-mean feature to clean training features."""
    def fit(self, seqs_clean):
        m = seqs_clean.mean(1)
        self.mu = m.mean(0)
        self.prec = LedoitWolf().fit(m).precision_
        return self

    def raw(self, seqs):
        d = seqs.mean(1) - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d))
