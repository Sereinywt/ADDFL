#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,csv,json
from pathlib import Path
from src.common import load_config,save_json
from src.pipeline import train_adv_if_needed,run_one


def main():
    ap=argparse.ArgumentParser(description='Measure PGD generation, adversarial updates, feature/proxy/detector stages and peak memory.')
    ap.add_argument('--config',default='config/revision_config.json');ap.add_argument('--dataset',required=True)
    ap.add_argument('--model',required=True);ap.add_argument('--noise',required=True);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--distribution',choices=['uniform','gaussian'],default='uniform');ap.add_argument('--k',type=int,default=5)
    ap.add_argument('--force-train-adv',action='store_true');ap.add_argument('--per-seed',action='store_true')
    a=ap.parse_args();cfg=load_config(a.config)
    adv,adv_info=train_adv_if_needed(cfg,a.dataset,a.model,a.noise,force=a.force_train_adv,seed=a.seed,per_seed=a.per_seed)
    run=run_one(cfg,a.dataset,a.model,a.noise,a.seed,a.distribution,a.k,'full',adv_checkpoint=adv,
                save_features=False,adv_checkpoint_policy='per_seed' if a.per_seed else 'shared')
    t={k:v for k,v in run.items() if k.endswith('_s') or k.endswith('_mib')}
    t.update({'adv_checkpoint_status':adv_info.get('status'),'adv_training_s':adv_info.get('elapsed_s',0.0),
              'pgd_generation_s':adv_info.get('pgd_generation_s',0.0),'adv_update_s':adv_info.get('adv_update_s',0.0),
              'adv_peak_memory_mib':adv_info.get('peak_memory_mib',0.0),
              'end_to_end_s':float(adv_info.get('elapsed_s',0.0))+float(run.get('total_s',0.0)),
              'dataset':a.dataset,'model':a.model,'noise':a.noise,'seed':a.seed,'distribution':a.distribution,'k':a.k,
              'adv_checkpoint':adv})
    out=Path(cfg['output_root'])/'efficiency'/a.dataset/a.model/a.noise/f'seed_{a.seed}';out.mkdir(parents=True,exist_ok=True)
    save_json({'adversarial_training':adv_info,'localization_pipeline':run,'combined':t},out/'runtime_breakdown.json')
    with open(out/'runtime_breakdown.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(t.keys()));w.writeheader();w.writerow(t)
    print(json.dumps(t,indent=2,ensure_ascii=False));print('OUTPUT:',out)
if __name__=='__main__':main()
