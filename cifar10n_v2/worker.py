import argparse, json, random, time, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

def main():
 p=argparse.ArgumentParser(); p.add_argument('--work',required=True); p.add_argument('--method',required=True); p.add_argument('--model',required=True); p.add_argument('--seed',type=int,required=True); a=p.parse_args()
 work=Path(a.work).resolve(); root=work/'CIFAR10'; method=a.method
 random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
 args=SimpleNamespace(dataset=str(root),dataset_name='CIFAR10',model=str(work/'original.pth'),model_name=a.model,class_path=str(work/'classes.json'),model_args=str(work/'model_args.pth'),image_size='(32,32,3)',image_set='train',hook_layer='avgpool' if a.model=='ResNet18' else 'features',rm_ratio=.05,retrain_epoch=10,retrain_bs=64,slice_num=1,ablation='None')
 # Metadata only, not model-generated features; exact dataset iteration order.
 data_s={str(c):[f'{c}/{f.name}' for f in sorted((root/'train'/str(c)).glob('*.png'))] for c in range(10)}
 paths=[p for v in data_s.values() for p in v]; assert len(paths)==50000
 feature=root/'feature'/a.model; result=root/'results'/a.model
 torch.cuda.synchronize(); start=time.perf_counter()
 if method=='DFauLo':
  from dfaulo import DfauLo
  df=DfauLo(args); features,t1,t2=df.Feature_Summary(data_s); names,_,scores,t3=df.Iteration(features)
  stages={'select_subset_s':t1,'mutation_extraction_s':t2,'initialize_susp_s':t3}
 else:
  from baselines import Baselines
  feature.mkdir(parents=True,exist_ok=False); result.mkdir(parents=True,exist_ok=False)
  if method in ('NCNV','Random','Uncertainty'): (feature/'image_list.json').write_text(json.dumps(paths))
  bs=Baselines(args); names,scores,internal=(bs.Random() if method=='Random' else getattr(bs,method)(data_s)); stages={'source_internal_s':internal}
  if method=='CleanLab': scores=(-np.asarray(scores)).tolist()
 torch.cuda.synchronize()
 (work/'ranking.json').write_text(json.dumps(list(zip(names,scores))))
 stages['total_s']=time.perf_counter()-start; (work/'stages.json').write_text(json.dumps(stages,indent=2))
if __name__=='__main__': main()
