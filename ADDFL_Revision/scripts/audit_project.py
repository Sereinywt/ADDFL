#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse, os, json
from pathlib import Path
from src.common import load_config, resolve_dataset_paths, resolve_clean_checkpoint, resolve_adv_checkpoint, get_noise_root, get_name2fault_path, load_json, list_class_files


def main():
    ap=argparse.ArgumentParser(description='Audit ADDFL revision data/checkpoint paths without modifying anything.')
    ap.add_argument('--config',default='config/revision_config.json')
    ap.add_argument('--datasets',nargs='*')
    ap.add_argument('--noises',nargs='*')
    args=ap.parse_args(); cfg=load_config(args.config)
    dnames=args.datasets or list(cfg['datasets'].keys()); noises=args.noises or cfg['noise_types']
    legacy_roots=[Path(x) for x in cfg.get('legacy_output_roots',[]) if Path(x).is_dir()]
    legacy_adv=[]
    for root in legacy_roots:
        try:
            for ck in root.rglob('model_adv.pth'):
                legacy_adv.append(str(ck))
        except Exception as e: print('[WARN] legacy checkpoint scan failed:',root,repr(e))
    report={'project_root':cfg['project_root'],'dataset_root':cfg['dataset_root'],'output_root':cfg['output_root'],
            'legacy_output_roots':[str(x) for x in legacy_roots],'legacy_adv_checkpoint_candidates':legacy_adv,'items':[]}
    print('=== ADDFL Revision project audit ===')
    print('project_root:',cfg['project_root']); print('dataset_root:',cfg['dataset_root']); print('output_root:',cfg['output_root'])
    for ds in dnames:
        dcfg=cfg['datasets'][ds]
        cp=Path(cfg['dataset_root'])/dcfg['class_json']; mp=Path(cfg['dataset_root'])/dcfg['model_args']
        for model in dcfg['models']:
            clean=resolve_clean_checkpoint(cfg,ds,model)
            for noise in noises:
                nr=get_noise_root(cfg,noise,ds); fault=get_name2fault_path(nr)
                candidates=[p for p in legacy_adv if ds in Path(p).parts and model in Path(p).parts and noise in Path(p).parts]
                item={'dataset':ds,'model':model,'noise':noise,'legacy_adv_candidates':candidates,'class_json_exists':cp.is_file(),
                      'model_args_exists':mp.is_file(),'clean_checkpoint':clean,'clean_checkpoint_exists':bool(clean and os.path.isfile(clean)),
                      'noisy_root':nr,'noisy_root_exists':os.path.isdir(nr),'name2isfault':fault,
                      'name2isfault_exists':bool(fault),'adv_checkpoint':resolve_adv_checkpoint(cfg,noise,ds,model)}
                if cp.is_file() and os.path.isdir(nr):
                    try:
                        cmap=load_json(cp); item['num_classes']=len(cmap)
                        item['num_noisy_images']=len(list_class_files(nr,cmap))
                        if fault:
                            fmap=load_json(fault); item['fault_map_entries']=len(fmap)
                            item['fault_entries_positive']=sum(1 for v in fmap.values() if v is True or str(v).lower() in ('1','true','yes'))
                    except Exception as e: item['scan_error']=repr(e)
                report['items'].append(item)
                print(f"[{ds:8s} {model:8s} {noise:20s}] data={'OK' if item['noisy_root_exists'] else 'MISS'} clean_ckpt={'OK' if item['clean_checkpoint_exists'] else 'MISS'} adv_ckpt={'OK' if item['adv_checkpoint'] else 'MISS'} fault={'OK' if item['name2isfault_exists'] else 'MISS'}")
    out=Path(cfg['output_root'])/'audit'/'project_audit.json'; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nSaved:',out)

if __name__=='__main__': main()
