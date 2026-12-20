#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse, csv, json
from pathlib import Path
from collections import Counter
from src.common import load_config,load_json,list_class_files,get_noise_root,save_json


def main():
    ap=argparse.ArgumentParser(description='Audit actual corruption counts from folder contents and name2isfault.json.')
    ap.add_argument('--config',default='config/revision_config.json'); ap.add_argument('--dataset',required=True)
    ap.add_argument('--noise',required=True); ap.add_argument('--expected-ratio',type=float,default=None)
    a=ap.parse_args(); cfg=load_config(a.config); dcfg=cfg['datasets'][a.dataset]
    cmap=load_json(Path(cfg['dataset_root'])/dcfg['class_json']); root=get_noise_root(cfg,a.noise,a.dataset)
    rows=list_class_files(root,cmap); fmap_path=Path(root)/'name2isfault.json'
    if not fmap_path.is_file(): raise FileNotFoundError(f'Missing {fmap_path}')
    raw=load_json(fmap_path); fault_map={}
    for k,v in raw.items():
        val=1 if v is True or str(v).lower() in ('1','true','yes') else 0
        fault_map[str(k).replace('\\','/')]=val; fault_map[Path(str(k)).name]=val
        import re
        mm=re.search(r'__([0-9]+\.[A-Za-z0-9]+)$',Path(str(k)).name)
        if mm: fault_map[mm.group(1)]=val
    total=len(rows); positives=0; per_class=Counter(); per_class_n=Counter(); missing=[]
    for path,label,rel in rows:
        per_class_n[label]+=1; val=fault_map.get(rel,fault_map.get(Path(rel).name,None))
        if val is None: missing.append(rel); val=0
        positives+=int(val); per_class[label]+=int(val)
    report={'dataset':a.dataset,'noise':a.noise,'root':root,'total_samples':total,'fault_samples':positives,
            'actual_fault_ratio':positives/max(total,1),'expected_ratio':a.expected_ratio,
            'missing_fault_annotations':len(missing),'per_class':{str(cmap_inv):{'n':per_class_n[cmap_inv],'faults':per_class[cmap_inv],
            'ratio':per_class[cmap_inv]/max(per_class_n[cmap_inv],1)} for cmap_inv in sorted(cmap.values())},
            'name2isfault_entries':len(raw)}
    out=Path(cfg['output_root'])/'audit'/'noise'/a.dataset/f'{a.noise}.json'; save_json(report,out)
    print(json.dumps(report,indent=2,ensure_ascii=False)); print('\nREPORT:',out)
    if missing: print('WARNING: first missing annotation keys:',missing[:20])

if __name__=='__main__': main()
