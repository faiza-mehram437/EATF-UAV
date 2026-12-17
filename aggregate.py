"""STAGE 3: 5-seed tables (mean +- SD) and figures, read ONLY from the result files.
Nothing in here is typed by hand, so the paper can always be regenerated."""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from eatf.config import ATTACKS_HELD_IN, ATTACKS_ZERO_DAY

NICE = {"heldin_test": "Held-in test (FGSM+PGD)", "calibration": "Calibration split",
        "deepfool": "DeepFool (zero-day)", "squareattack": "SquareAttack (zero-day)", "cw": "C&W (zero-day)"}
METRICS = ["acc", "precision", "recall", "f1", "auc", "tpr_at_fpr1", "tpr_at_fpr5"]


def _md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:          # tabulate not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def ms(v, pct=True):
    v = np.asarray(v, float) * (100 if pct else 1)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs"); a = ap.parse_args()
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "seeds", "seed_*", "results.json")))]
    if not R:
        raise SystemExit("no seed results found")
    tab = os.path.join(a.out, "tables"); fig = os.path.join(a.out, "figures")
    os.makedirs(tab, exist_ok=True); os.makedirs(fig, exist_ok=True)
    seeds = [r["seed"] for r in R]
    md = [f"# EATF results — {len(R)} seeds {seeds}\n", "Split per seed: " + json.dumps(R[0].get("split", {}))[:400] + "\n",
          "All values mean ± SD over seeds. Thresholds come from the calibration split only.\n"]

    # long CSV with every number
    rows = []
    for r in R:
        for m, per in r["results"].items():
            for t, modes in per.items():
                for mode, d in modes.items():
                    rows.append(dict(seed=r["seed"], method=m, target=t, windows=mode, **d))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(tab, "all_results_long.csv"), index=False)

    # Table 1: counts
    c = R[0]["window_counts"]
    t1 = [("Training", c["train_clean"], sum(c[f"train_{x}"] for x in ATTACKS_HELD_IN)),
          ("Calibration (tau*, normalisers, early stop)", c["cal_clean"], sum(c[f"cal_{x}"] for x in ATTACKS_HELD_IN)),
          ("Held-in test: FGSM + PGD", c["test_clean"], sum(c[f"test_{x}"] for x in ATTACKS_HELD_IN))] + \
         [(NICE[x], c["zd_clean"], c[f"zd_{x}"]) for x in ATTACKS_ZERO_DAY]
    t1 = pd.DataFrame(t1, columns=["Set", "Clean windows", "Attack windows"])
    t1["Total"] = t1.iloc[:, 1] + t1.iloc[:, 2]
    t1.to_csv(os.path.join(tab, "table1_counts.csv"), index=False)
    md += [f"## Table 1 – windows (T=10, stride 1; dataset = {R[0].get('dataset', 'det')}; splits share no clip/image)\n", _md(t1), ""]

    def block(methods, targets, mode, metrics, title, fname):
        out = []
        for m in methods:
            for t in targets:
                s = df[(df.method == m) & (df.target == t) & (df.windows == mode)]
                row = {"Method": m, "Set": NICE[t]}
                for k in metrics:
                    row[k] = ms(s[k])
                row["TP/FP/FN/TN (mean)"] = "/".join(f"{s[x].mean():.1f}" for x in ["tp", "fp", "fn", "tn"])
                out.append(row)
        o = pd.DataFrame(out); o.to_csv(os.path.join(tab, fname), index=False)
        md.extend([f"## {title}\n", _md(o), ""])

    T_ALL = ["heldin_test"] + ATTACKS_ZERO_DAY
    block(["only_Ct", "EATF"], T_ALL, "overlapping", METRICS,
          "Table 2/5 – LSTM-only (C_t) vs EATF", "table_main_lstm_vs_eatf.csv")
    block(["EATF", "LogReg_fusion", "Mahalanobis", "LID", "only_Ct"], T_ALL, "overlapping", ["auc", "tpr_at_fpr5", "recall", "precision"],
          "Comparison with baselines (Reviewer 1)", "table_baselines.csv")
    abl = ["EATF"] + [f"EATF_minus_{s}" for s in ["Cs", "Ct", "Ce", "Ca"]] + [f"only_{s}" for s in ["Cs", "Ct", "Ce", "Ca"]]
    block(abl, ATTACKS_ZERO_DAY, "overlapping", ["auc", "tpr_at_fpr5", "recall"],
          "Table 8 – ablation (each variant re-calibrated on the calibration split)", "table_ablation.csv")
    block(["only_Ct", "only_Ct_shuffled_order", "T1_single_frame", "MeanPool_MLP"], T_ALL, "overlapping",
          ["auc", "tpr_at_fpr5", "recall"],
          "Does temporal order help? LSTM vs shuffled order, single frame (T=1), mean pooling (Reviewer 2 #3)",
          "table_temporal_baselines.csv")
    block(["only_Ct", "EATF"], T_ALL, "non_overlapping", METRICS,
          "Robustness: non-overlapping windows only (stride = T)", "table_main_non_overlapping.csv")

    # tau*
    tau = pd.DataFrame([{"seed": r["seed"], **{k: r["tau"][k] for k in ["EATF", "only_Ct", "LogReg_fusion"]}} for r in R])
    tau.to_csv(os.path.join(tab, "tau_star.csv"), index=False)
    md += ["## tau* per seed\n", _md(tau), ""]

    # signal statistics (Tables 3, 4, 6)
    sets = ["test_clean"] + [f"test_{x}" for x in ATTACKS_HELD_IN] + ["zd_clean"] + [f"zd_{x}" for x in ATTACKS_ZERO_DAY]
    srows = []
    for st in sets:
        for sig in ["Cs", "Ct", "Ce", "Ca", "T_EATF", "IF_raw"]:
            v = [r["signal_stats"][st][sig] for r in R]
            srows.append({"Set": st, "Signal": sig, "N": v[0]["n"],
                          **{k: ms([x[k] for x in v], pct=False) for k in ["mean", "std", "min", "max"]}})
    sdf = pd.DataFrame(srows); sdf.to_csv(os.path.join(tab, "table_signal_stats.csv"), index=False)
    md += ["## Tables 3/4/6 – signal statistics\n", _md(sdf), ""]

    # Mann-Whitney
    mw = pd.DataFrame([{"seed": r["seed"], "test": k, **v} for r in R for k, v in r["mann_whitney"].items()])
    mw.to_csv(os.path.join(tab, "mann_whitney_non_overlapping.csv"), index=False)
    mwm = mw.groupby("test").agg(n_clean=("n_clean", "first"), U=("U", "mean"), p_median=("p", "median"),
                                 rank_biserial=("rank_biserial", "mean")).reset_index()
    md += ["## Mann–Whitney (non-overlapping windows, independent samples)\n", _md(mwm), ""]

    # attack + head stats
    ast = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "attack_stats_*.json")))]
    adf = pd.DataFrame(ast); adf.to_csv(os.path.join(tab, "attack_stats.csv"), index=False)
    md += ["## Attack statistics (pixel space [0,1])\n", _md(adf), "",
           "## Attacker head\n", "```\n" + open(os.path.join(a.out, "head_report.json")).read() + "\n```", ""]
    open(os.path.join(a.out, "RESULTS.md"), "w").write("\n".join(md))

    # ---------------- figures (seed with smallest id) ----------------
    S = np.load(os.path.join(a.out, "seeds", f"seed_{min(seeds)}", "signals.npz"))
    plt.figure(figsize=(5, 4.5))
    for t in T_ALL:
        neg = S["test_clean__T"] if t == "heldin_test" else S["zd_clean__T"]
        pos = np.concatenate([S[f"test_{x}__T"] for x in ATTACKS_HELD_IN]) if t == "heldin_test" else S[f"zd_{t}__T"]
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        fpr, tpr, _ = roc_curve(y, 1 - np.r_[neg, pos])
        auc_mean = df[(df.method == "EATF") & (df.target == t) & (df.windows == "overlapping")].auc
        plt.plot(fpr, tpr, label=f"{NICE[t]} (AUC {auc_mean.mean():.3f}±{auc_mean.std(ddof=0):.3f})")
    plt.plot([0, 1], [0, 1], "k:", lw=0.8); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=7)
    plt.title("EATF ROC"); plt.tight_layout(); plt.savefig(os.path.join(fig, "roc_eatf.png"), dpi=200); plt.close()

    plt.figure(figsize=(7, 4))
    data = [S[f"{k}__T"] for k in sets]
    plt.boxplot(data, showfliers=False)
    plt.xticks(range(1, len(sets) + 1), [k.replace("test_", "held-in ").replace("zd_", "ZD ") for k in sets])
    taus = tau.EATF.values
    plt.axhline(taus.mean(), color="r", ls="--", label=f"tau* = {taus.mean():.3f} ± {taus.std():.3f}")
    plt.ylabel("Trust score T"); plt.xticks(rotation=30, fontsize=8); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(fig, "trust_distributions.png"), dpi=200); plt.close()

    plt.figure(figsize=(8, 4)); w = 0.8 / len(abl); x = np.arange(len(ATTACKS_ZERO_DAY))
    for i, m in enumerate(abl):
        v = [df[(df.method == m) & (df.target == t) & (df.windows == "overlapping")].auc for t in ATTACKS_ZERO_DAY]
        plt.bar(x + i * w, [s.mean() for s in v], w, yerr=[s.std(ddof=0) for s in v], label=m, capsize=2)
    plt.xticks(x + 0.4 - w / 2, [NICE[t] for t in ATTACKS_ZERO_DAY]); plt.ylabel("AUC (zero-day)")
    plt.legend(fontsize=6, ncol=3); plt.tight_layout(); plt.savefig(os.path.join(fig, "ablation_auc.png"), dpi=200); plt.close()
    print("wrote", os.path.join(a.out, "RESULTS.md"), "and", tab, fig)


if __name__ == "__main__":
    main()
