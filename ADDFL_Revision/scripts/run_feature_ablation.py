#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,csv
from pathlib import Path
from src.common import load_config
from src.pipeline import run_one,train_adv_if_needed


def main():
    ap=argparse.ArgumentParser(description='Feature block ablation: probability, loss, discrepancy, full.')
    ap.add_argument('--config',default='config/revision_config.json'); ap.add_argument('--dataset',default='KMNIST')
    ap.add_argument('--model',default='LeNet5'); ap.add_argument('--noise',default='RandomLabelNoise')
    ap.add_argument('--distribution',choices=['uniform','gaussian'],default='uniform'); ap.add_argument('--k',type=int,default=5)
    ap.add_argument('--seeds',nargs='*',type=int); ap.add_argument('--train-adv-if-missing',action='store_true')
    a=ap.parse_args(); cfg=load_config(a.config); seeds=a.seeds or cfg.get('seeds',[42,43,44,45,46]); rows=[]
    if a.train_adv_if_missing: train_adv_if_needed(cfg,a.dataset,a.model,a.noise)
    for mode in ('probability','loss','discrepancy','full'):
        for seed in seeds:
            print(f'=== feature ablation: {mode}, seed={seed} ===',flush=True)
            r=run_one(cfg,a.dataset,a.model,a.noise,seed,a.distribution,a.k,mode,save_features=False)
            rows.append(r); print(r,flush=True)
    out=Path(cfg['output_root'])/'tables'/'feature_ablation_raw.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('SAVED:',out)

if __name__=='__main__': main()
