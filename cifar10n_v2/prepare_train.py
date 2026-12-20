import argparse, json, time, random
from pathlib import Path
import numpy as np
import torch
from torchvision import datasets, transforms
from PIL import Image
from torch.utils.data import DataLoader
from torch import nn
import sys
p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--labels',required=True); p.add_argument('--project',required=True); p.add_argument('--noise',required=True,choices=['aggre_label','random_label1','random_label2','random_label3','worse_label']); p.add_argument('--model',default='ResNet18',choices=['ResNet18','VGG']); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=50); p.add_argument('--workers',type=int,default=4); p.add_argument('--batch',type=int,default=128); a=p.parse_args()
root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import models
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
# Source labels are trusted official CIFAR-N release; never pass to ranking subprocesses.
labels=torch.load(a.labels,map_location='cpu',weights_only=False)
raw=datasets.CIFAR10(str(root.parent.parent.parent/'raw_cifar'),train=True,download=True)
y=np.asarray(labels[a.noise],dtype=np.int64); clean=np.asarray(raw.targets)
assert y.shape==clean.shape==(50000,) and np.array_equal(np.asarray(labels['clean_label']),clean) and np.all((y>=0)&(y<10))
train=root/'data'/'train'; train.mkdir(parents=True)
for c in range(10): (train/str(c)).mkdir()
for i,(x,c) in enumerate(zip(raw.data,y)): Image.fromarray(x).save(train/str(c)/f'{i:05d}.png')
test=datasets.CIFAR10(str(root.parent.parent.parent/'raw_cifar'),train=False,download=True)
test_dir=root/'test'; test_dir.mkdir()
for c in range(10): (test_dir/str(c)).mkdir()
for i,(x,c) in enumerate(zip(test.data,test.targets)): Image.fromarray(x).save(test_dir/str(c)/f'{i:05d}.png')
(root/'truth.json').write_text(json.dumps({f'{i:05d}.png':int(v) for i,v in enumerate(y!=clean)}))
(root/'classes.json').write_text(json.dumps({str(i):i for i in range(10)}))
mean=(.4914,.4822,.4465); std=(.2023,.1994,.2010)
eval_tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])
train_tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(mean,std)])
torch.save({'transform':eval_tf,'loss_fn':nn.CrossEntropyLoss(),'optimizer':'Adam','num_classes':10},root/'model_args.pth')
model=(models.ResNet18_CIFAR() if a.model=='ResNet18' else models.VGG()).cuda()
loader=DataLoader(datasets.ImageFolder(train,transform=train_tf),batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=True,generator=torch.Generator().manual_seed(a.seed))
opt=torch.optim.Adam(model.parameters(),lr=.001); criterion=nn.CrossEntropyLoss(); torch.cuda.synchronize(); t=time.perf_counter()
for e in range(a.epochs):
 model.train(); total=correct=0
 for x,z in loader:
  x,z=x.cuda(),z.cuda(); opt.zero_grad(); out=model(x); loss=criterion(out,z); loss.backward(); opt.step(); correct+=(out.argmax(1)==z).sum().item(); total+=len(z)
 print(f'epoch {e+1}/{a.epochs} noisy_train_acc={correct/total:.5f}',flush=True)
torch.cuda.synchronize(); torch.save(model.state_dict(),root/'original.pth'); (root/'train_time.json').write_text(json.dumps({'seconds':time.perf_counter()-t,'noise_rate':float((y!=clean).mean()),'epochs':a.epochs,'seed':a.seed,'model':a.model}))
