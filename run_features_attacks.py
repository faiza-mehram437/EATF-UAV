"""STAGE 1 (run ONCE, expensive): clean features, attacker's head, all 5 attacks.

Everything is cached in <out>/cache, chunk by chunk, so an interrupted run resumes.
Held-in attacks (FGSM, PGD) are generated for the whole held-in pool;
zero-day attacks (DeepFool, SquareAttack, C&W) only for the zero-day pool.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn

from eatf.config import PROFILES, POOL_SEED, HEAD_SEED, ATTACKS_HELD_IN, ATTACKS_ZERO_DAY
from eatf.data import build_pool, load_batch
from eatf.models import Backbone, AttackedClassifier, extract_features
from eatf.attacks import art_classifier, make_attack, perturbation_stats

CHUNK = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder containing VisDrone2019-VID-train / -val (or DET)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--profile", default="cpu", choices=list(PROFILES))
    ap.add_argument("--no_pretrained", action="store_true", help="smoke tests only")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--weights", default=None, help="local ResNet50 ImageNet .pth (no internet needed)")
    ap.add_argument("--head_from", default=None, help="reuse a trained head (e.g. DET head.pt); labels := its clean predictions")
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(a.out, "cache"); os.makedirs(cache, exist_ok=True)
    json.dump(prof.dict(), open(os.path.join(a.out, "profile.json"), "w"), indent=2)

    pool = build_pool(a.data_root, prof, POOL_SEED)
    json.dump({k: v["paths"] for k, v in pool.items()}, open(os.path.join(a.out, "pool_images.json"), "w"))
    np.savez(os.path.join(cache, "pool_meta.npz"), heldin_clip=pool["heldin"]["clip"],
             zeroday_clip=pool["zeroday"]["clip"], heldin_label=pool["heldin"]["labels"],
             zeroday_label=pool["zeroday"]["labels"])
    print(f"pool: {len(pool['heldin']['paths'])} held-in frames / {len(set(pool['heldin']['clip']))} clips, "
          f"{len(pool['zeroday']['paths'])} zero-day frames / {len(set(pool['zeroday']['clip']))} clips")
    torch.manual_seed(HEAD_SEED)   # only matters for --no_pretrained smoke tests
    backbone = Backbone(pretrained=not a.no_pretrained, weights_path=a.weights).to(device)

    # ---- 1. clean features -------------------------------------------------
    clean = {}
    for key in ["heldin", "zeroday"]:
        f = os.path.join(cache, f"feat_clean_{key}.npy")
        if not os.path.exists(f):
            t = time.time(); feats = []
            P = pool[key]["paths"]
            for i in range(0, len(P), 32):
                feats.append(extract_features(backbone, load_batch(P[i:i + 32]), device))
            np.save(f, np.concatenate(feats)); print(f"clean {key} features {time.time()-t:.0f}s")
        clean[key] = np.load(f)

    # ---- 2. attacker's auxiliary head (dominant-category labels) ----------
    model = AttackedClassifier(backbone, prof.n_classes).to(device)
    head_f = os.path.join(a.out, "head.pt")
    if a.head_from and not os.path.exists(head_f):
        import shutil; shutil.copy(a.head_from, head_f)
    if a.head_from:
        model.head.load_state_dict(torch.load(head_f, map_location=device))
        with torch.no_grad():
            for key in ["heldin", "zeroday"]:
                pool[key]["labels"] = model.head(torch.from_numpy(clean[key]).to(device)).argmax(1).cpu().numpy()
        np.savez(os.path.join(cache, "pool_meta.npz"), heldin_clip=pool["heldin"]["clip"],
                 zeroday_clip=pool["zeroday"]["clip"], heldin_label=pool["heldin"]["labels"],
                 zeroday_label=pool["zeroday"]["labels"])
    yh, yz = pool["heldin"]["labels"], pool["zeroday"]["labels"]
    if not os.path.exists(head_f):
        torch.manual_seed(HEAD_SEED)
        X = torch.from_numpy(clean["heldin"]).to(device); Y = torch.from_numpy(yh).long().to(device)
        opt = torch.optim.Adam(model.head.parameters(), lr=1e-3)
        for ep in range(60):
            perm = torch.randperm(len(X), device=device)
            for i in range(0, len(X), 128):
                b = perm[i:i + 128]
                opt.zero_grad(); nn.functional.cross_entropy(model.head(X[b]), Y[b]).backward(); opt.step()
        torch.save(model.head.state_dict(), head_f)
    model.head.load_state_dict(torch.load(head_f, map_location=device))
    with torch.no_grad():
        ph = model.head(torch.from_numpy(clean["heldin"]).to(device)).argmax(1).cpu().numpy()
        pz = model.head(torch.from_numpy(clean["zeroday"]).to(device)).argmax(1).cpu().numpy()
    maj = float(np.bincount(yz, minlength=prof.n_classes).max() / len(yz))
    json.dump(dict(head_acc_heldin_pool=float((ph == yh).mean()), head_acc_zeroday_pool=float((pz == yz).mean()),
                   majority_baseline_zeroday=maj), open(os.path.join(a.out, "head_report.json"), "w"), indent=2)
    print("attacker head:", open(os.path.join(a.out, "head_report.json")).read())

    # ---- 3. attacks (chunked, resumable) ------------------------------------
    clf = art_classifier(model, prof.n_classes, device)
    jobs = [(n, "heldin") for n in ATTACKS_HELD_IN] + [(n, "zeroday") for n in ATTACKS_ZERO_DAY]
    for name, key in jobs:
        d = os.path.join(cache, name); os.makedirs(d, exist_ok=True)
        merged = os.path.join(cache, f"feat_{name}.npy")
        if os.path.exists(merged):
            continue
        atk = make_attack(name, clf, prof, model=model, device=device)
        P = pool[key]["paths"]; Y = pool[key]["labels"]; pc = ph if key == "heldin" else pz
        t0 = time.time()
        for k, i in enumerate(range(0, len(P), CHUNK)):
            cf = os.path.join(d, f"chunk_{k:05d}.npz")
            if os.path.exists(cf):
                continue
            x = load_batch(P[i:i + CHUNK]); y = Y[i:i + CHUNK]
            xa = np.clip(atk.generate(x, y).astype(np.float32), 0, 1)
            with torch.no_grad():
                pa = model(torch.from_numpy(xa).to(device)).argmax(1).cpu().numpy()
            st = perturbation_stats(x, xa, pc[i:i + CHUNK], pa, y)
            np.savez(cf, feats=extract_features(backbone, xa, device), **st)
            print(f"{name}: {min(i+CHUNK,len(P))}/{len(P)}  {time.time()-t0:.0f}s", flush=True)
        parts = [np.load(os.path.join(d, f)) for f in sorted(os.listdir(d))]
        feats = np.concatenate([p["feats"] for p in parts])
        stats = {s: np.concatenate([p[s] for p in parts]) for s in ["linf", "l2", "flipped", "wrong"]}
        json.dump(dict(attack=name, n=len(feats), linf_mean=float(stats["linf"].mean()),
                       linf_max=float(stats["linf"].max()), l2_mean=float(stats["l2"].mean()),
                       label_flip_rate=float(stats["flipped"].mean()),
                       misclassified_rate=float(stats["wrong"].mean()),
                       seconds=time.time() - t0),
                  open(os.path.join(a.out, f"attack_stats_{name}.json"), "w"), indent=2)
        np.save(merged, feats)
    print("STAGE 1 COMPLETE")


if __name__ == "__main__":
    main()
