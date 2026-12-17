import numpy as np, json, sys
from sklearn.metrics import roc_auc_score
OUT=sys.argv[1]; TAU=0.4592; seeds=[42,123,456,789,1000]
sets=[('Held-in test (FGSM+PGD)','test_clean',['test_fgsm','test_pgd'])]+[(n,'zd_clean',[f'zd_{a}']) for n,a in [('DeepFool','deepfool'),('SquareAttack','squareattack'),('C&W','cw')]]
rows={}
for s in seeds:
    S=np.load(f'{OUT}/seeds/seed_{s}/signals.npz')
    T=lambda k: np.mean([S[f'{k}__{x}'] for x in ['Cs','Ct','Ce','Ca']],0)
    for name,neg,poss in sets:
        tn=T(neg); tp=np.concatenate([T(p) for p in poss])
        TP=(tp<TAU).sum(); FN=len(tp)-TP; FP=(tn<TAU).sum(); TN=len(tn)-FP
        acc=(TP+TN)/(len(tp)+len(tn)); pr=TP/(TP+FP) if TP+FP else np.nan; rc=TP/len(tp); f1=2*pr*rc/(pr+rc) if TP and pr==pr else 0
        rows.setdefault(name,[]).append([acc,pr,rc,f1,TP,FP,FN,TN])
for n,v in rows.items():
    v=np.array(v,float); m=np.nanmean(v,0); sd=np.nanstd(v,0)
    print(f'{n:26s} acc {100*m[0]:.2f}±{100*sd[0]:.2f}  prec {100*m[1]:.2f}  rec {100*m[2]:.2f}±{100*sd[2]:.2f}  F1 {100*m[3]:.2f}  TP/FP/FN/TN {m[4]:.1f}/{m[5]:.1f}/{m[6]:.1f}/{m[7]:.1f}')
