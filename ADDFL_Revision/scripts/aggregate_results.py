#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,csv,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from src.common import load_config

METRICS=['pobl_10','rauc','apfd','auc_roc','total_s','feature_extraction_s','proxy_construction_s','detector_training_s']

def main():
    ap=argparse.ArgumentParser(description='Aggregate raw revision experiment CSVs into mean +/- sample SD.')
    ap.add_argument('--config',default='config/revision_config.json'); ap.add_argument('--input',nargs='*')
    a=ap.parse_args(); cfg=load_config(a.config); root=Path(cfg['output_root'])/'tables'
    files=[Path(x) for x in a.input] if a.input else [root/'main_matrix_raw.csv',root/'proxy_sensitivity_raw.csv',root/'proxy_construction_ablation_raw.csv',root/'feature_ablation_raw.csv']+sorted(root.glob('noise_ratio_*.csv'))
    rows=[]
    for p in files:
        if not p.is_file(): continue
        with open(p,newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f): r['_source']=p.name; rows.append(r)
    if not rows: raise FileNotFoundError('No input result CSV found. Run experiments first.')
    keys=['dataset','model','noise','distribution','k','feature_mode','proxy_type','requested_noise_ratio']
    groups=defaultdict(list)
    for r in rows: groups[tuple(r.get(k,'') for k in keys)].append(r)
    out=[]
    for key,rs in sorted(groups.items()):
        z={k:v for k,v in zip(keys,key)}; z['n_runs']=len(rs)
        for m in METRICS:
            vals=[]
            for r in rs:
                try:
                    v=float(r.get(m,''))
                    if math.isfinite(v): vals.append(v)
                except Exception: pass
            z[m+'_mean']=float(np.mean(vals)) if vals else ''
            z[m+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else (0.0 if vals else '')
        out.append(z)
    outpath=root/'revision_mean_std.csv'; root.mkdir(parents=True,exist_ok=True)
    with open(outpath,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print('Aggregated groups:',len(out)); print('Saved:',outpath)

if __name__=='__main__': main()
