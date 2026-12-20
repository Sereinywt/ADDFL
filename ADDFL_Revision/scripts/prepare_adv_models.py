#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,csv,traceback
from src.common import load_config,resolve_adv_checkpoint
from src.pipeline import train_adv_if_needed

def main():
    ap=argparse.ArgumentParser(description='Prepare shared or seed-specific independent adversarial checkpoints.')
    ap.add_argument('--config',default='config/revision_config.json');ap.add_argument('--datasets',nargs='*');ap.add_argument('--noises',nargs='*')
    ap.add_argument('--force',action='store_true');ap.add_argument('--per-seed',action='store_true');ap.add_argument('--seeds',nargs='*',type=int)
    a=ap.parse_args();cfg=load_config(a.config)
    dsets=a.datasets or list(cfg['datasets']);noises=a.noises or cfg['noise_types'];rows=[]
    seeds=(a.seeds or cfg.get('seeds',[42,43,44,45,46])) if a.per_seed else [42]
    for ds in dsets:
      for model in cfg['datasets'][ds]['models']:
       for noise in noises:
        for seed in seeds:
         try:
          old=resolve_adv_checkpoint(cfg,noise,ds,model,seed=seed if a.per_seed else None,allow_legacy=not a.per_seed)
          path,info=train_adv_if_needed(cfg,ds,model,noise,force=a.force,seed=seed,per_seed=a.per_seed)
          row={'dataset':ds,'model':model,'noise':noise,'seed':seed if a.per_seed else 'shared',
               'previous_checkpoint':old or '',**info}
         except Exception as e:
          row={'dataset':ds,'model':model,'noise':noise,'seed':seed if a.per_seed else 'shared','status':'failed','error':repr(e)};traceback.print_exc()
         rows.append(row);print(row,flush=True)
    out=Path(cfg['output_root'])/'tables'/'adv_checkpoint_preparation.csv';out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w',newline='',encoding='utf-8') as f:
      fields=sorted(set().union(*(r.keys() for r in rows)));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print('SAVED:',out)
if __name__=='__main__':main()
