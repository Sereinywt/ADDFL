#!/usr/bin/env python3
"""Convert official CIFAR-10N PyTorch-order human labels + original CIFAR-10 Python archive.
Does not touch legacy CIFAR10 data or checkpoints. Clean reference used ONLY for flags.
"""
import argparse, json, os, pickle, shutil, tarfile, tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image

VERSIONS = {'aggre':('aggre_label','RealLabelNoiseAggre'),
            'worst':('worse_label','RealLabelNoiseWorst'),
            'rand1':('random_label1','RealLabelNoiseRand1'),
            'rand2':('random_label2','RealLabelNoiseRand2'),
            'rand3':('random_label3','RealLabelNoiseRand3')}

def parse_orig(archive):
    x, y = [], []
    with tarfile.open(archive, 'r:*') as arc:
        members={m.name.rstrip('/').split('/')[-1]:m for m in arc.getmembers() if m.isfile()}
        for k in range(1,6):
            name=f'data_batch_{k}'
            if name not in members: raise RuntimeError(f'CIFAR-10 archive lacks {name}')
            f=arc.extractfile(members[name]); ob=pickle.load(f,encoding='bytes')
            a=np.asarray(ob[b'data'], dtype=np.uint8)
            labels=ob.get(b'labels',ob.get(b'fine_labels'))
            if a.ndim!=2 or a.shape[1]!=3072 or len(a)!=len(labels):raise RuntimeError(f'Invalid {name}')
            x.append(a); y.extend(labels)
    x=np.concatenate(x); y=np.asarray(y, dtype=np.int64)
    if x.shape!=(50000,3072) or y.shape!=(50000,) or not np.all((y>=0)&(y<10)):
        raise RuntimeError('CIFAR-10 original archive has unexpected shape or labels')
    return x,y

def load_labels(path,key):
    try: ob=torch.load(path, map_location='cpu', weights_only=False)
    except TypeError: ob=torch.load(path,map_location='cpu')
    if not isinstance(ob,dict) or not {'clean_label',key}.issubset(ob):
        raise RuntimeError('The official file must contain clean_label and '+key)
    out=[]
    for k in ('clean_label',key):
        a=ob[k]
        if isinstance(a,torch.Tensor):a=a.detach().cpu().numpy()
        a=np.asarray(a)
        if a.shape!=(50000,) or not np.all(np.isfinite(a)) or not np.all(a==a.astype('int64')) or not np.all((a>=0)&(a<=9)):
            raise RuntimeError('Invalid '+k)
        out.append(a.astype(np.int64))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--human-pt',required=True)
    p.add_argument('--archive',required=True)
    p.add_argument('--root',default='dataset')
    p.add_argument('--version',choices=list(VERSIONS), default='aggre')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    for item in (a.human_pt,a.archive):
        if not Path(item).is_file():p.error('Missing input file: '+item)
    key, subdir=VERSIONS[a.version]
    root=Path(a.root); parent=root/subdir/'CIFAR10'; dest=parent/'train'
    if parent.exists():p.error('Output already exists; refusing overwrite: '+str(parent))
    images,orig=parse_orig(a.archive)
    human_clean, human_noisy=load_labels(a.human_pt,key)
    mismatch=np.flatnonzero(orig!=human_clean)
    if mismatch.size:
        raise RuntimeError(f'CIFAR-10 image order mismatch ({len(mismatch)} mismatches, first={mismatch[0]}); STOP. Use official Python-order .pt file.')
    flags=(human_clean!=human_noisy)
    n=int(flags.sum())
    print(f'[OK] All 50000 clean reference labels match original CIFAR10 Python image order')
    print(f'[INFO] Noise {key}: {n}/50000 = {100*n/50000:.3f}%')
    if a.dry_run:
        print('[OK] Dry run only; no output created');return
    parent.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.build-cifar10n-',dir=str(parent.parent)))
    try:
        for i in range(10):(temp/'train'/str(i)).mkdir(parents=True)
        fault_map={}
        for idx, (image,noisy,fault) in enumerate(zip(images,human_noisy,flags)):
            filename=f'{idx:05d}.png'
            rgb=image.reshape(3,32,32).transpose(1,2,0)
            Image.fromarray(rgb).save(temp/'train'/str(int(noisy))/filename)
            fault_map[filename]=int(fault)
            if (idx+1)%10000==0:print('[INFO] exported',idx+1,flush=True)
        (temp/'train'/'name2isfault.json').write_text(json.dumps(fault_map,separators=(',',':')))
        (temp/'classes.json').write_text(json.dumps({str(i):i for i in range(10)},indent=2))
        (temp/'metadata.json').write_text(json.dumps({'dataset':'CIFAR10N','label_version':key,
           'n_samples':50000,'n_faults':n,'rate':n/50000,'clean_label_used_for_training':False,
           'label_order':'Original CIFAR-10 Python indices','label_groundtruth':'clean_label mismatch used for evaluation only'}, indent=2))
        temp.rename(parent)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True);raise
    print('[OK] Training folder:',dest)
    print('[OK] Ground-truth mapping:',dest/'name2isfault.json')
    print('[OK] Existing CIFAR-10 and CIFAR-100 data left unchanged')

if __name__=='__main__':main()
