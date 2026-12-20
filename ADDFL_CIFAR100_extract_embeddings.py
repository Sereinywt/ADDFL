#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract original ResNet18's 512-D penultimate features for DIF and SimiFeat.
Output stores sample filenames and embeddings, without any ADDFL adversarial features.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils.models import ResNet18_CIFAR


class WithPaths(torch.utils.data.Dataset):
    def __init__(self, root, transform):
        self.ds = datasets.ImageFolder(root=str(root), transform=transform)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        img,_ = self.ds[i]
        return img, str(Path(self.ds.samples[i][0]).name)


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--train-root', required=True)
    pa.add_argument('--checkpoint', required=True)
    pa.add_argument('--out', required=True)
    pa.add_argument('--batch-size', type=int, default=128)
    pa.add_argument('--workers', type=int, default=4)
    a=pa.parse_args()
    transform=transforms.Compose([transforms.ToTensor(),
      transforms.Normalize((0.5071,0.4867,0.4408),(0.2675,0.2565,0.2761))])
    ds=WithPaths(a.train_root,transform)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=ResNet18_CIFAR(num_classes=100)
    try:
        state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    except TypeError:
        state=torch.load(a.checkpoint,map_location='cpu')
    model.load_state_dict(state,strict=True)
    model=model.to(device).eval()
    collected=[]
    def hook(_, inputs, out):
        collected.append(out.detach().flatten(1).cpu().numpy())
    handle=model.avgpool.register_forward_hook(hook)
    names=[]; feats=[]
    with torch.no_grad():
        for images,keys in loader:
            collected.clear()
            _=model(images.to(device))
            if len(collected)!=1:
                raise ValueError('Expected a single avgpool activation per forward pass')
            feats.append(collected[0]);names.extend(keys)
    handle.remove()
    x=np.concatenate(feats).astype(np.float32)
    if len(names)!=len(set(names)) or x.shape!=(len(ds),512):
        raise ValueError(f'Duplicate IDs or incorrect shape: {x.shape}, names={len(names)}')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,names=np.array(names),embeddings=x)
    print('[OK]',out,'n=',len(names),'dim=',x.shape[1],'device=',device)
    print('[NOTE] ImageFolder label ordering does not affect embedding extraction; original observed labels not used.')
if __name__=='__main__':main()
