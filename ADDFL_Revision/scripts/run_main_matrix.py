#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

"""Sequential final 40-setting ADDFL main matrix; no parallel launches."""
import argparse,csv,traceback,json
from pathlib import Path
from src.common import load_config,resolve_adv_checkpoint
from src.pipeline import run_one,train_adv_if_needed


def main():
    ap=argparse.ArgumentParser(description='Run final ADDFL main matrix sequentially across dataset/model/noise/seed combinations.')
    ap.add_argument('--config',default='config/revision_config.json'); ap.add_argument('--seeds',nargs='*',type=int)
    ap.add_argument('--datasets',nargs='*'); ap.add_argument('--noises',nargs='*')
    ap.add_argument('--distribution',choices=['uniform','gaussian']); ap.add_argument('--k',type=int)
    ap.add_argument('--train-adv-if-missing',action='store_true'); ap.add_argument('--stop-on-error',action='store_true')
    a=ap.parse_args(); cfg=load_config(a.config)
    seeds=a.seeds or cfg.get('seeds',[42,43,44,45,46]); datasets=a.datasets or list(cfg['datasets'])
    noises=a.noises or cfg['noise_types']; dist=a.distribution or cfg.get('final_proxy_distribution','uniform')
    adv_policy=cfg.get('main_experiment',{}).get('adv_checkpoint_policy','shared')
    if adv_policy not in ('shared','per_seed'):
        raise ValueError('main_experiment.adv_checkpoint_policy must be shared or per_seed')
    k=a.k or int(cfg.get('final_proxy_k',5)); rows=[]; failures=[]
    for ds in datasets:
        for model in cfg['datasets'][ds]['models']:
            for noise in noises:
                for seed in seeds:
                    adv=resolve_adv_checkpoint(cfg,noise,ds,model,
                        seed=seed if adv_policy=='per_seed' else None,
                        allow_legacy=(adv_policy=='shared'))
                    if not adv and a.train_adv_if_missing:
                        try:
                            adv,info=train_adv_if_needed(cfg,ds,model,noise,seed=seed,
                                per_seed=(adv_policy=='per_seed'))
                            print('[ADV]',info,flush=True)
                        except Exception as e:
                            failures.append({'dataset':ds,'model':model,'noise':noise,'seed':seed,
                                             'stage':'adv_train','error':repr(e)})
                            print('[ERROR] adv training failed:',failures[-1],flush=True)
                            traceback.print_exc()
                            if a.stop_on_error: raise
                            continue
                    if not adv:
                        failures.append({'dataset':ds,'model':model,'noise':noise,'seed':seed,
                                         'stage':'checkpoint','error':'adversarial checkpoint missing'})
                        print('[SKIP] missing adv checkpoint:',failures[-1],flush=True)
                        continue
                    print(f'\n=== MAIN {ds}/{model}/{noise} seed={seed} policy={adv_policy} ===',flush=True)
                    try:
                        r=run_one(cfg,ds,model,noise,seed,dist,k,'full',adv_checkpoint=adv,
                                  save_features=True,adv_checkpoint_policy=adv_policy)
                        rows.append(r); print('[RESULT]',r,flush=True)
                    except Exception as e:
                        failures.append({'dataset':ds,'model':model,'noise':noise,'seed':seed,
                                         'stage':'main_run','error':repr(e)})
                        print('[ERROR]',failures[-1],flush=True); traceback.print_exc()
                        if a.stop_on_error: raise
    out=Path(cfg['output_root'])/'tables'; out.mkdir(parents=True,exist_ok=True)
    if rows:
        with open(out/'main_matrix_raw.csv','w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (out/'main_matrix_failures.json').write_text(json.dumps(failures,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'\nDONE: successes={len(rows)} failures={len(failures)} output={out}',flush=True)

if __name__=='__main__': main()
