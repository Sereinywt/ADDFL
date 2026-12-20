#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

"""Generate and evaluate random label/data noise at multiple rates in isolated folders."""
import argparse,csv,subprocess,sys
from pathlib import Path
from src.common import load_config
from src.pipeline import run_one,train_adv_if_needed


def main():
    ap=argparse.ArgumentParser(description='Run 5/10/20% random noise sensitivity on one dataset/model.')
    ap.add_argument('--config',default='config/revision_config.json');ap.add_argument('--dataset',default='KMNIST')
    ap.add_argument('--model',default='LeNet5');ap.add_argument('--kind',choices=['RandomLabelNoise','RandomDataNoise'],required=True)
    ap.add_argument('--ratios',nargs='*',type=float,default=[.05,.10,.20]);ap.add_argument('--seeds',nargs='*',type=int)
    ap.add_argument('--distribution',choices=['uniform','gaussian'],default='uniform');ap.add_argument('--k',type=int,default=5)
    ap.add_argument('--external-pool')
    a=ap.parse_args();cfg=load_config(a.config);seeds=a.seeds or cfg.get('seeds',[42,43,44,45,46]);rows=[]
    project=Path(__file__).resolve().parents[1]
    for ratio in a.ratios:
      for seed in seeds:
        noise_name=f'{a.kind}_r{int(round(ratio*100)):02d}_s{seed}'
        cmd=[sys.executable,'-u',str(project/'scripts'/'generate_noise_ratio.py'),'--config',a.config,
             '--dataset',a.dataset,'--kind',a.kind,'--ratio',str(ratio),'--seed',str(seed)]
        if a.external_pool:cmd += ['--external-pool',a.external_pool]
        print('GENERATE:', ' '.join(cmd),flush=True);subprocess.run(cmd,cwd=project,check=True)
        adv,info=train_adv_if_needed(cfg,a.dataset,a.model,noise_name,force=False)
        print('ADV:',info,flush=True)
        r=run_one(cfg,a.dataset,a.model,noise_name,seed,a.distribution,a.k,'full',adv_checkpoint=adv,save_features=True)
        r['requested_noise_ratio']=ratio;r['noise_generation_seed']=seed;rows.append(r);print('RESULT:',r,flush=True)
    out=Path(cfg['output_root'])/'tables'/f'noise_ratio_{a.kind}_{a.dataset}_{a.model}.csv';out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
    print('SAVED:',out)
if __name__=='__main__':main()
