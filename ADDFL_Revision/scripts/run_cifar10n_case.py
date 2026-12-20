#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,csv,json
from pathlib import Path
import numpy as np, torch
from src.common import load_config,load_json,build_model,load_checkpoint,load_transform,save_json,set_seed,get_input_size,state_distance
from src.feature_engine import extract_proxy_features,feature_from_logits,feature_indices,select_reference_indices
from src.pipeline import fit_detector
from src.metrics import ranking_metrics
from src.manifest import AnnotationManifestDataset
from torch.utils.data import DataLoader


def main():
    ap=argparse.ArgumentParser(description='Re-evaluate CIFAR-10N using a manifest with noisy and reference labels.')
    ap.add_argument('--config',default='config/revision_config.json'); ap.add_argument('--manifest',required=True)
    ap.add_argument('--image-root',required=True); ap.add_argument('--clean-checkpoint',required=True); ap.add_argument('--adv-checkpoint',required=True)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--distribution',choices=['uniform','gaussian'],default='uniform')
    ap.add_argument('--k',type=int,default=5); ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--path-col',default='image_path'); ap.add_argument('--noisy-col',default='noisy_label'); ap.add_argument('--reference-col',default='reference_label')
    a=ap.parse_args(); cfg=load_config(a.config); set_seed(a.seed); dsname='CIFAR10'; modelname='ResNet18'
    cmap=load_json(Path(cfg['dataset_root'])/cfg['datasets'][dsname]['class_json']); nc=len(cmap); device=cfg.get('device','cuda:0')
    if str(device).startswith('cuda') and not torch.cuda.is_available(): device='cpu'
    mo=build_model(cfg,dsname,modelname,nc); ma=build_model(cfg,dsname,modelname,nc)
    load_checkpoint(mo,a.clean_checkpoint,True); load_checkpoint(ma,a.adv_checkpoint,True); mo.to(device).eval(); ma.to(device).eval()
    pair_distance=state_distance(mo,ma)
    if not pair_distance.get('compatible',False) or pair_distance.get('l2',0.0)<=1e-10:
        raise RuntimeError(f'Clean/Adv checkpoints are not distinct: {pair_distance}')
    transform,transform_source=load_transform(cfg,dsname); input_size=get_input_size(cfg,dsname,modelname)
    ds=AnnotationManifestDataset(a.manifest,a.image_root,transform,input_size,a.path_col,a.noisy_col,a.reference_col)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=cfg.get('num_workers',4),pin_memory=torch.cuda.is_available())
    feats=[]; paths=[]; noisy=[]; ref=[]
    with torch.inference_mode():
        for x,y,p,r in loader:
            x=x.to(device); y=y.to(device); lo=mo(x); la=ma(x); f,_=feature_from_logits(lo,la,y,nc)
            feats.append(f.cpu().numpy()); paths.extend(list(p)); noisy.extend(y.cpu().tolist()); ref.extend(r.tolist())
    X=np.concatenate(feats).astype(np.float32); noisy=np.asarray(noisy); ref=np.asarray(ref)
    pcfg=cfg.get('proxy',{}); proxy,_,proxy_t=extract_proxy_features(mo,ma,transform,input_size,nc,a.k,a.distribution,device,a.seed,a.batch_size,
        pcfg.get('gaussian_mean',.5),pcfg.get('gaussian_std',.2))
    ref_idx=select_reference_indices(X,noisy,nc); clf,idx,_=fit_detector(X,noisy,proxy,nc,'full',pcfg.get('detector_C',1.),pcfg.get('detector_max_iter',1000),pcfg.get('detector_class_weight','balanced'))
    scores=clf.predict_proba(X[:,idx])[:,1]; fault=(noisy!=ref).astype(int)
    fmap={str(p):int(v) for p,v in zip(paths,fault)}; metrics=ranking_metrics(paths,scores,fmap)
    order=np.argsort(-scores,kind='mergesort'); ranked=[[paths[i],float(scores[i]),int(noisy[i]),int(ref[i]),int(fault[i])] for i in order]
    out=Path(cfg['output_root'])/'real_world'/'CIFAR10N'/f'seed_{a.seed}'/f'{a.distribution}_k{a.k}'; out.mkdir(parents=True,exist_ok=True)
    save_json({'dataset':'CIFAR10N','model':modelname,'seed':a.seed,'proxy_distribution':a.distribution,'k':a.k,
               'n_samples':len(paths),'n_label_inconsistent':int(fault.sum()),'actual_inconsistency_rate':float(fault.mean()),
               'metrics':metrics,'proxy_generation_s':proxy_t,'transform_source':transform_source,
               'clean_checkpoint':a.clean_checkpoint,'adv_checkpoint':a.adv_checkpoint,'model_pair_distance':pair_distance},out/'result.json')
    save_json(ranked,out/'ranked_scores.json')
    with open(out/'ranked_scores.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['image_path','suspiciousness','noisy_label','reference_label','label_inconsistent']); w.writerows(ranked)
    print(json.dumps(metrics,indent=2)); print('N=',len(paths),'faults=',int(fault.sum()),'OUTPUT=',out)

if __name__=='__main__': main()
