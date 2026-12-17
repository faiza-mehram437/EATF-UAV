"""STAGE 2 (cheap, repeated for every seed): split -> windows -> LSTM -> SHAP -> IF ->
signals -> tau* (Youden, calibration split only) -> evaluation on untouched test splits.

Per seed the held-in pool is re-split BY IMAGE into train / cal / test, so no image (and no
overlapping window) is shared between training, calibration and reporting.
cal  = early stopping + all min-max normalisers + every threshold
test = held-in numbers reported in the paper
zero-day = DeepFool / SquareAttack / C&W, never seen before evaluation
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import mannwhitneyu

from eatf.config import PROFILES, SEEDS, ATTACKS_HELD_IN, ATTACKS_ZERO_DAY
from eatf.models import LSTMDetector, MeanPoolMLP
from eatf import signals as S
from eatf.metrics import youden_tau, report, learned_fusion

SIG = ["Cs", "Ct", "Ce", "Ca"]


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


def train_lstm(prof, Xtr, ytr, Xcal, ycal, device, seed, make=None):
    set_seed(seed)
    m = (make() if make else LSTMDetector(2048, prof.lstm_hidden, prof.lstm_layers, prof.lstm_dropout)).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=prof.lstm_lr)
    w = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float32, device=device)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(prof.lstm_epochs):
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), prof.lstm_batch):
            b = perm[i:i + prof.lstm_batch]
            opt.zero_grad()
            nn.functional.cross_entropy(m(Xt[b].to(device)), yt[b].to(device), weight=w).backward()
            opt.step()
        p = S.temporal_clean_prob(m, Xcal, device)
        acc = float(((p < 0.5).astype(int) == ycal).mean()); hist.append(acc)
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= prof.lstm_patience:
                break
    m.load_state_dict(best_state)
    return m, dict(epochs_run=len(hist), best_cal_acc=best, cal_acc_history=hist)


def describe(v):
    return dict(n=int(len(v)), mean=float(np.mean(v)), std=float(np.std(v)),
                median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))


def run_seed(seed, prof, cache, out, device):
    t0 = time.time(); set_seed(seed); rng = np.random.RandomState(seed)
    T = prof.seq_len
    F = {k: np.load(os.path.join(cache, f"feat_{k}.npy"))
         for k in ["clean_heldin", "clean_zeroday"] + ATTACKS_HELD_IN + ATTACKS_ZERO_DAY}

    # ---------- split of the held-in pool: by CLIP (VID) or by IMAGE (DET) -----------------
    meta = np.load(os.path.join(cache, "pool_meta.npz"))
    hclip, zclip = meta["heldin_clip"], meta["zeroday_clip"]
    if prof.dataset == "det":
        perm = rng.permutation(len(hclip))
        cut1, cut2 = prof.n_train, prof.n_train + prof.n_cal
        parts = {"train": perm[:cut1], "cal": perm[cut1:cut2], "test": perm[cut2:]}
        groups = {sp: [np.sort(ix)] for sp, ix in parts.items()}      # sorted stills = one "stream"
        zgroups = [np.arange(len(zclip))]
        split_info = {sp: int(len(ix)) for sp, ix in parts.items()}
    else:
        clips = rng.permutation(np.unique(hclip))
        parts = {"cal": clips[:prof.cal_clips], "test": clips[prof.cal_clips:prof.cal_clips + prof.test_clips],
                 "train": clips[prof.cal_clips + prof.test_clips:]}
        groups = {sp: [np.where(hclip == c)[0] for c in sorted(cs)] for sp, cs in parts.items()}
        zgroups = [np.where(zclip == c)[0] for c in np.unique(zclip)]
        split_info = {sp: dict(clips=[int(c) for c in sorted(cs)], frames=int(sum(len(g) for g in groups[sp])))
                      for sp, cs in parts.items()}
    W, NOV = {}, {}
    for sp, gs in groups.items():
        W[f"{sp}_clean"], NOV[f"{sp}_clean"] = S.windows_for(F["clean_heldin"], gs, T)
        for a in ATTACKS_HELD_IN:
            W[f"{sp}_{a}"], NOV[f"{sp}_{a}"] = S.windows_for(F[a], gs, T)
    W["zd_clean"], NOV["zd_clean"] = S.windows_for(F["clean_zeroday"], zgroups, T)
    for a in ATTACKS_ZERO_DAY:
        W[f"zd_{a}"], NOV[f"zd_{a}"] = S.windows_for(F[a], zgroups, T)
    counts = {k: int(len(v)) for k, v in W.items()}

    def stack(sp):
        X = np.concatenate([W[f"{sp}_clean"]] + [W[f"{sp}_{a}"] for a in ATTACKS_HELD_IN])
        y = np.r_[np.zeros(len(W[f"{sp}_clean"])), np.ones(sum(len(W[f"{sp}_{a}"]) for a in ATTACKS_HELD_IN))]
        return X, y.astype(int)

    Xtr, ytr = stack("train"); Xcal, ycal = stack("cal")

    # ---------- LSTM (C_t) ---------------------------------------------------------
    lstm, lstm_log = train_lstm(prof, Xtr, ytr, Xcal, ycal, device, seed)
    torch.save(lstm.state_dict(), os.path.join(out, "lstm.pt"))
    # baselines for Reviewer 2 comment 3: no temporal context (T=1) and order-free mean pooling
    t1, t1_log = train_lstm(prof, Xtr[:, -1:], ytr, Xcal[:, -1:], ycal, device, seed)
    mp, mp_log = train_lstm(prof, Xtr, ytr, Xcal, ycal, device, seed,
                            make=lambda: MeanPoolMLP(2048, prof.lstm_hidden, prof.lstm_dropout))

    # ---------- SHAP background + Isolation Forest on CLEAN TRAIN SHAP patterns ------
    ctr = W["train_clean"]
    pick = rng.permutation(len(ctr))
    bg = ctr[pick[:prof.shap_background]]
    if_fit = ctr[pick[prof.shap_background:prof.shap_background + prof.if_fit_sequences]]
    iso = S.fit_isolation_forest(S.shap_attr(lstm, bg, if_fit, device, prof.shap_nsamples),
                                 prof.if_estimators, seed)
    maha = S.Mahalanobis().fit(ctr)
    lid = S.LID(k=prof.lid_k, seed=seed).fit(ctr)

    # ---------- raw signals for every evaluation set ----------------------------------
    eval_sets = [k for k in W if not k.startswith("train")]
    raw = {}
    for k in eval_sets:
        X = W[k]; att = S.shap_attr(lstm, bg, X, device, prof.shap_nsamples)
        raw[k] = dict(cs=S.spatial_raw(X), ct=S.temporal_clean_prob(lstm, X, device),
                      ce=S.explain_scalar(att), a=S.if_raw(iso, att), maha=maha.raw(X), lid=lid.raw(X),
                      t1=S.temporal_clean_prob(t1, X[:, -1:], device), mp=S.temporal_clean_prob(mp, X, device),
                      ct_shuf=S.temporal_clean_prob(lstm, X, device, shuffle_time=True,
                                                    rng=np.random.RandomState(seed)))
    cal_keys = ["cal_clean"] + [f"cal_{a}" for a in ATTACKS_HELD_IN]
    cat = lambda f: np.concatenate([raw[k][f] for k in cal_keys])
    nz = {f: S.MinMax().fit(cat(f)) for f in ["cs", "ce", "a", "maha", "lid"]}

    def conf(k):
        r = raw[k]
        return dict(Cs=nz["cs"](r["cs"]), Ct=r["ct"], Ce=1 - nz["ce"](r["ce"]), Ca=1 - nz["a"](r["a"]),
                    Maha=1 - nz["maha"](r["maha"]), LID=1 - nz["lid"](r["lid"]), T1=r["t1"], MP=r["mp"],
                    Ct_shuf=r["ct_shuf"])
    C = {k: conf(k) for k in eval_sets}

    # ---------- methods: EATF, single signals, drop-one ablations, baselines ----------
    def mean_of(names):
        return lambda c: np.mean([c[n] for n in names], 0)
    methods = {"EATF": mean_of(SIG)}
    for s_ in SIG:
        methods[f"only_{s_}"] = mean_of([s_])
        methods[f"EATF_minus_{s_}"] = mean_of([x for x in SIG if x != s_])
    methods["Mahalanobis"] = lambda c: c["Maha"]
    methods["LID"] = lambda c: c["LID"]
    methods["T1_single_frame"] = lambda c: c["T1"]
    methods["MeanPool_MLP"] = lambda c: c["MP"]
    sig_mat = lambda c: np.stack([c[s_] for s_ in SIG], 1)
    cal_C = {f: np.concatenate([C[k][f] for k in cal_keys]) for f in SIG + ["Maha", "LID", "T1", "MP", "Ct_shuf"]}
    _, lr_trust = learned_fusion(sig_mat(cal_C), ycal)
    methods["LogReg_fusion"] = lambda c: lr_trust(sig_mat(c))

    taus = {m: youden_tau(ycal, f(cal_C)) for m, f in methods.items()}
    methods["only_Ct_shuffled_order"] = lambda c: c["Ct_shuf"]
    taus["only_Ct_shuffled_order"] = taus["only_Ct"]

    def eval_pair(m, neg, poss, nonoverlap=False):
        f = methods[m]
        sel = (lambda k: NOV[k]) if nonoverlap else (lambda k: slice(None))
        tn = f(C[neg])[sel(neg)]; tp = np.concatenate([f(C[p])[sel(p)] for p in poss])
        y = np.r_[np.zeros(len(tn)), np.ones(len(tp))].astype(int)
        return report(y, np.r_[tn, tp], taus[m])

    targets = {"heldin_test": ("test_clean", [f"test_{a}" for a in ATTACKS_HELD_IN]),
               "calibration": ("cal_clean", [f"cal_{a}" for a in ATTACKS_HELD_IN])}
    for a in ATTACKS_ZERO_DAY:
        targets[a] = ("zd_clean", [f"zd_{a}"])
    results = {m: {t: {"overlapping": eval_pair(m, n, p), "non_overlapping": eval_pair(m, n, p, True)}
                   for t, (n, p) in targets.items()} for m in methods}

    # ---------- signal statistics (paper Tables 3, 4, 6) + Mann-Whitney ------------------
    stats = {}
    for k in eval_sets:
        stats[k] = {s_: describe(C[k][s_]) for s_ in SIG}
        stats[k]["T_EATF"] = describe(methods["EATF"](C[k]))
        stats[k]["IF_raw"] = describe(raw[k]["a"])
        stats[k]["SHAP_mean_abs_raw"] = describe(raw[k]["ce"])
    mw = {}
    for a in ATTACKS_ZERO_DAY:      # non-overlapping windows only -> independent samples
        for name, f in [("IF_raw", lambda k: raw[k]["a"]), ("T_EATF", lambda k: methods["EATF"](C[k]))]:
            x, y = f("zd_clean")[NOV["zd_clean"]], f(f"zd_{a}")[NOV[f"zd_{a}"]]
            u, p = mannwhitneyu(x, y, alternative="two-sided")
            mw[f"{a}_{name}"] = dict(n_clean=len(x), n_attack=len(y), U=float(u), p=float(p),
                                     rank_biserial=float(1 - 2 * u / (len(x) * len(y))))

    np.savez_compressed(os.path.join(out, "signals.npz"),
                        **{f"{k}__{s_}": C[k][s_] for k in eval_sets for s_ in SIG},
                        **{f"{k}__T": methods["EATF"](C[k]) for k in eval_sets})
    res = dict(seed=seed, dataset=prof.dataset, window_counts=counts, split=split_info,
               lstm=lstm_log, t1_detector=t1_log, meanpool_detector=mp_log, tau=taus, results=results, signal_stats=stats, mann_whitney=mw,
               seconds=time.time() - t0)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    prof = PROFILES[json.load(open(os.path.join(a.out, "profile.json")))["name"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in a.seeds:
        d = os.path.join(a.out, "seeds", f"seed_{s}"); os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "results.json")):
            print(f"seed {s}: done already"); continue
        r = run_seed(s, prof, os.path.join(a.out, "cache"), d, device)
        e = r["results"]["EATF"]
        print(f"seed {s}: tau*={r['tau']['EATF']:.4f}  " +
              "  ".join(f"{t}: AUC={e[t]['overlapping']['auc']:.3f} rec={e[t]['overlapping']['recall']:.3f}"
                        for t in ["heldin_test"] + ATTACKS_ZERO_DAY) + f"  ({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
