import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression


def youden_tau(y, trust):
    """y: 1=attack. Alert if trust < tau. Maximise TPR-FPR on score = 1-trust."""
    fpr, tpr, thr = roc_curve(y, 1.0 - trust)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(1.0 - thr[k]) if np.isfinite(thr[k]) else 0.5


def report(y, trust, tau):
    """Counts-first report so every percentage can be rechecked by hand."""
    s = 1.0 - trust
    pred = (trust < tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = len(y)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    return dict(n=int(n), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                acc=(tp + tn) / n, precision=prec, recall=rec, f1=f1,
                auc=float(roc_auc_score(y, s)),
                tpr_at_fpr1=float(np.interp(0.01, fpr, tpr)),
                tpr_at_fpr5=float(np.interp(0.05, fpr, tpr)),
                tau=float(tau))


def learned_fusion(X_cal, y_cal):
    """Logistic regression on the four signals (non-equal-weight baseline)."""
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_cal, y_cal)
    return lr, lambda X: lr.predict_proba(X)[:, 0]          # trust = P(clean)
