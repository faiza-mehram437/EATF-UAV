"""DET: regenerate FGSM, PGD (held-in pool) and SquareAttack (zero-day pool) with eps in the
original pipeline's normalised units (true image bounds). Everything else (clean features,
head, DeepFool, C&W) is reused unchanged from the pixel-space run. Chunked + resumable."""
import json, os, sys, time, shutil, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eatf.config import PROFILES
from eatf.models import Backbone, AttackedClassifier, extract_features
from eatf.attacks import make_attack, art_classifier, perturbation_stats
from eatf.data import load_batch
SRC, OUT, IMG_HI, IMG_ZD = sys.argv[1:5]
which = sys.argv[5].split(',')
prof = PROFILES['paper_det_norm']; dev = torch.device('cpu'); torch.set_num_threads(int(os.environ.get('NT', '1')))
os.makedirs(f'{OUT}/cache', exist_ok=True)
for f in ['head.pt', 'head_report.json', 'attack_stats_deepfool.json', 'attack_stats_cw.json']:
    if not os.path.exists(f'{OUT}/{f}'): shutil.copy(f'{SRC}/{f}', f'{OUT}/{f}')
for f in ['pool_meta.npz', 'feat_clean_heldin.npy', 'feat_clean_zeroday.npy', 'feat_deepfool.npy', 'feat_cw.npy']:
    if not os.path.exists(f'{OUT}/cache/{f}'): shutil.copy(f'{SRC}/cache/{f}', f'{OUT}/cache/{f}')
d = prof.dict(); json.dump(d, open(f'{OUT}/profile.json', 'w'), indent=2)
P = json.load(open(f'{SRC}/pool_images.json'))
base = lambda p: os.path.basename(p.replace('\\', '/'))
paths = {'heldin': [f'{IMG_HI}/{base(p)}' for p in P['heldin']], 'zeroday': [f'{IMG_ZD}/{base(p)}' for p in P['zeroday']]}
meta = np.load(f'{OUT}/cache/pool_meta.npz')
labels = {'heldin': meta['heldin_label'], 'zeroday': meta['zeroday_label']}
bb = Backbone(weights_path='/root/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth').to(dev)
model = AttackedClassifier(bb, 10).to(dev); model.head.load_state_dict(torch.load(f'{OUT}/head.pt')); model.eval()
clf = art_classifier(model, 10, dev)
cleanF = {k: np.load(f'{OUT}/cache/feat_clean_{k}.npy') for k in ['heldin', 'zeroday']}
with torch.no_grad():
    pc = {k: model.head(torch.from_numpy(v)).argmax(1).numpy() for k, v in cleanF.items()}
for name in which:
    key = 'zeroday' if name == 'squareattack' else 'heldin'
    merged = f'{OUT}/cache/feat_{name}.npy'
    if os.path.exists(merged): continue
    cd = f'{OUT}/cache/{name}'; os.makedirs(cd, exist_ok=True)
    atk = make_attack(name, clf, prof, model=model, device=dev); t0 = time.time()
    Pk, Y = paths[key], labels[key]
    for k, i in enumerate(range(0, len(Pk), 16)):
        cf = f'{cd}/chunk_{k:05d}.npz'
        if os.path.exists(cf): continue
        x = load_batch(Pk[i:i + 16]); xa = atk.generate(x, Y[i:i + 16])
        with torch.no_grad(): pa = model(torch.from_numpy(xa)).argmax(1).numpy()
        st = perturbation_stats(x, xa, pc[key][i:i + 16], pa, Y[i:i + 16])
        np.savez(cf, feats=extract_features(bb, xa, dev), **st)
        print(f'{name}: {min(i+16, len(Pk))}/{len(Pk)} {time.time()-t0:.0f}s', flush=True)
    parts = [np.load(f'{cd}/{f}') for f in sorted(os.listdir(cd))]
    st = {s: np.concatenate([p[s] for p in parts]) for s in ['linf', 'l2', 'flipped', 'wrong']}
    json.dump(dict(attack=name, n=int(len(st['linf'])), eps_space='normalized', linf_mean=float(st['linf'].mean()),
                   linf_max=float(st['linf'].max()), l2_mean=float(st['l2'].mean()),
                   label_flip_rate=float(st['flipped'].mean()), misclassified_rate=float(st['wrong'].mean()),
                   seconds=time.time() - t0), open(f'{OUT}/attack_stats_{name}.json', 'w'), indent=2)
    np.save(merged, np.concatenate([p['feats'] for p in parts]))
print('DONE', which)
