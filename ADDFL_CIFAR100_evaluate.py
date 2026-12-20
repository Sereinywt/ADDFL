#!/usr/bin/env python3
"""Evaluate a complete noisy-data ranking against unique CIFAR-100 fault flags.
Produces corrected standard APFD, PoBL, RAUC and ROC AUC. Since the supplied
historical evaluation.py computes different APFD/PoBL formulas, do NOT compare
these numeric results against old tables without re-evaluating saved rankings.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fault-map',default='dataset/RandomLabelNoise/CIFAR100/train/name2isfault.json')
    p.add_argument('--ranking',default='experiments/cifar100/RandomLabelNoise/results/ResNet18/noManual_sorted_score_list.json')
    p.add_argument('--out',default='experiments/cifar100/metrics_cifar100.json')
    a=p.parse_args()
    faults=json.loads(Path(a.fault_map).read_text(encoding='utf8'))
    ranked=json.loads(Path(a.ranking).read_text(encoding='utf8'))
    if not isinstance(ranked,list) or not ranked:
        raise ValueError('Ranking must be a nonempty list')
    names=[]; scores=[]
    for i,item in enumerate(ranked):
        if not (isinstance(item,list) and len(item)==2):
            raise ValueError('Expected [filename, score] records; invalid row '+str(i))
        name=str(item[0]).split('/')[-1]
        names.append(name)
        scores.append(float(item[1]))
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate image IDs in ranking')
    missing=set(faults)-set(names)
    extra=set(names)-set(faults)
    if missing or extra:
        raise ValueError('Ranking and fault-map samples differ: %d missing, %d extra'%(len(missing),len(extra)))
    scores=np.array(scores,float)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite rank scores')
    if np.any(scores[1:]>scores[:-1]):
        raise ValueError('Ranking should be sorted descending by score')
    labels=np.array([int(bool(faults[n])) for n in names],int)
    n=len(labels); m=int(labels.sum())
    if not 0 < m < n:
        raise ValueError('Need at least one faulty and one clean sample')
    ranks=np.flatnonzero(labels==1)+1
    apfd=float(1.-ranks.sum()/(n*m)+1./(2*n))
    cutoffs=np.round(np.linspace(0,n,101)).astype(int)
    found=np.cumsum(labels)
    recall=np.array([found[k-1]/m if k>0 else 0. for k in cutoffs])
    best=np.minimum(cutoffs/m,1.)
    area=float(np.trapz(recall, dx=.01))
    ideal=float(np.trapz(best, dx=.01))
    output={
      'n_samples':n,'n_faults':m,'fault_ratio':m/n,
      'APFD':apfd,'RAUC':area/ideal,'PoBL@10%':float(recall[10]),
      'AUC-ROC':float(roc_auc_score(labels,scores)),
      'Precision@100':float(labels[:min(100,n)].mean()),
      'metric_protocol':'standard rank APFD (one-based positions), PoBL recall of all injected faults',
    }
    outfile=Path(a.out)
    outfile.parent.mkdir(parents=True,exist_ok=True)
    outfile.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))
    print('[OK] Saved:',outfile)
    print('[WARN] Previous uploaded evaluation.py used nonstandard APFD/PoBL definitions; harmonize BEFORE cross-dataset numeric comparisons.')

if __name__=='__main__': main()
