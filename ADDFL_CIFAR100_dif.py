#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DIF outlier baseline on original ResNet18's penultimate feature embeddings.
Uses same image IDs and evaluation interface as ADDFL. Input is label-free embeddings.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--embeddings',required=True)
    a.add_argument('--ranking',required=True)
    a.add_argument('--out',required=True)
    a.add_argument('--ensemble',type=int,default=50)
    a.add_argument('--estimators',type=int,default=6)
    a.add_argument('--seed',type=int,default=42)
    x=a.parse_args()
    from pyod.models.dif import DIF
    with np.load(x.embeddings,allow_pickle=False) as z:
        names=z['names'].astype(str).tolist()
        embeds=z['embeddings']
    entries=json.loads(Path(x.ranking).read_text())
    keys=[Path(str(i[0])).name for i in entries]
    if len(keys)!=len(names) or set(keys)!=set(names) or len(set(names))!=len(names):
        raise ValueError('Embedding sample IDs and ADDFL ranking do not match')
    idx={n:i for i,n in enumerate(names)}
    aligned=embeds[np.array([idx[n] for n in keys])]
    emb=StandardScaler().fit_transform(aligned).astype(np.float32)
    print(f'[DIF] n={len(emb)} dim={emb.shape[1]} ensemble={x.ensemble}',flush=True)
    clf=DIF(n_ensemble=x.ensemble,n_estimators=x.estimators,random_state=x.seed)
    clf.fit(emb)
    score=np.asarray(clf.decision_scores_,np.float64)
    if not np.isfinite(score).all() or len(score)!=len(keys):
        raise ValueError('Invalid DIF scores')
    order=np.lexsort((np.array(keys),-score))
    out=Path(x.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps([[keys[int(i)],float(score[int(i)])] for i in order])+'\n')
    print('[OK]',out)
    print('[NOTE] DIF ranks image-feature outliers; it does not directly diagnose wrong labels.')
if __name__=='__main__':main()
