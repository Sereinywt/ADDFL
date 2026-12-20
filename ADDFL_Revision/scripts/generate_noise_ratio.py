#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

"""Create isolated random-label/random-data noise datasets at 5/10/20%; never edits source data."""
import argparse,random,shutil,json,csv
from pathlib import Path
from collections import defaultdict
from PIL import Image
from src.common import load_config,load_json,resolve_under,IMG_EXTS,save_json,set_seed


def class_files(root,cmap):
    out={}
    for cname in sorted(cmap,key=lambda x:cmap[x]):
        d=Path(root)/cname
        out[cname]=sorted([p for p in d.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS]) if d.is_dir() else []
    return out


def all_pool_images(root):
    return sorted([p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS])


def main():
    ap=argparse.ArgumentParser(description='Generate controlled random noise variants into a new directory.')
    ap.add_argument('--config',default='config/revision_config.json'); ap.add_argument('--dataset',required=True)
    ap.add_argument('--kind',choices=['RandomLabelNoise','RandomDataNoise'],required=True)
    ap.add_argument('--ratio',type=float,required=True); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--external-pool'); ap.add_argument('--force',action='store_true')
    a=ap.parse_args(); cfg=load_config(a.config); set_seed(a.seed); random.seed(a.seed)
    dcfg=cfg['datasets'][a.dataset]; cmap=load_json(Path(cfg['dataset_root'])/dcfg['class_json'])
    clean_root=Path(cfg['dataset_root'])/dcfg['clean_train_root']; target=Path(cfg['dataset_root'])/f'{a.kind}_r{int(round(a.ratio*100)):02d}_s{a.seed}'/a.dataset/'train'
    if target.exists():
        if not a.force: raise FileExistsError(f'{target} exists; use --force only if you intend to replace this generated variant.')
        shutil.rmtree(target)
    target.mkdir(parents=True)
    src=class_files(clean_root,cmap); n_total=sum(len(v) for v in src.values())
    if n_total==0: raise RuntimeError(f'No source images under {clean_root}')
    fault_map={}; manifest=[]
    if a.kind=='RandomLabelNoise':
        class_names=sorted(cmap,key=lambda x:cmap[x]);
        for cname,files in src.items():
            n_fault=int(round(len(files)*a.ratio)); selected=set(random.sample(files,n_fault)) if n_fault else set()
            for p in files:
                if p in selected:
                    candidates=[x for x in class_names if x!=cname]; dst_class=random.choice(candidates)
                    fault=1
                else: dst_class=cname; fault=0
                out_name=p.name
                if (target/dst_class/out_name).exists(): out_name=f'{p.stem}__from_{cname}{p.suffix}'
                dest=target/dst_class/out_name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
                rel=f'{dst_class}/{out_name}'; fault_map[rel]=fault
                manifest.append({'source':str(p),'relative_path':rel,'observed_class':dst_class,'fault':fault})
    else:
        pool=a.external_pool or resolve_under(cfg['dataset_root'],cfg.get('noise_ratio',{}).get('external_pool','OriginalTrainData/MNIST/train'))
        pool_files=all_pool_images(pool)
        if not pool_files: raise RuntimeError(f'External image pool empty: {pool}')
        for cname,files in src.items():
            n_fault=int(round(len(files)*a.ratio)); selected=set(random.sample(files,n_fault)) if n_fault else set()
            for p in files:
                if p in selected:
                    ext=random.choice(pool_files); src_img=ext; out_name=f'fault_{cname}_{p.stem}_{ext.stem}{ext.suffix}'; fault=1
                else: src_img=p; out_name=p.name; fault=0
                dest=target/cname/out_name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src_img,dest)
                rel=f'{cname}/{out_name}'; fault_map[rel]=fault
                manifest.append({'source':str(src_img),'replaced_original':str(p) if fault else '',
                                 'relative_path':rel,'observed_class':cname,'fault':fault})
    save_json(fault_map,target/'name2isfault.json')
    with open(target/'fault_manifest.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0].keys())); w.writeheader(); w.writerows(manifest)
    meta={'dataset':a.dataset,'kind':a.kind,'requested_ratio':a.ratio,'seed':a.seed,'n_total':len(manifest),
          'n_fault':sum(fault_map.values()),'actual_ratio':sum(fault_map.values())/max(len(fault_map),1),
          'source_root':str(clean_root),'external_pool':a.external_pool if a.kind=='RandomDataNoise' else None,
          'output_root':str(target)}
    save_json(meta,target/'noise_metadata.json'); print(json.dumps(meta,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
