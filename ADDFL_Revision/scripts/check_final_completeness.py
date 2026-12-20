#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,csv,json,math
from pathlib import Path
from collections import Counter
from src.common import load_config,save_json

def main():
    ap=argparse.ArgumentParser(description='Check whether the final main experiment matrix is complete and metrics are valid.')
    ap.add_argument('--config',default='config/revision_config.json');ap.add_argument('--csv',default=None);a=ap.parse_args()
    cfg=load_config(a.config);p=Path(a.csv) if a.csv else Path(cfg['output_root'])/'tables'/'main_matrix_raw.csv'
    if not p.is_file():raise FileNotFoundError(p)
    with open(p,newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    seeds=cfg.get('seeds',[42,43,44,45,46]);noises=cfg['noise_types'];expected=set()
    for ds,dcfg in cfg['datasets'].items():
      for model in dcfg['models']:
       for noise in noises:
        for seed in seeds:expected.add((ds,model,noise,str(seed)))
    counts=Counter((r.get('dataset'),r.get('model'),r.get('noise'),str(r.get('seed'))) for r in rows)
    observed=set(counts);missing=sorted(expected-observed);unexpected=sorted(observed-expected);duplicates={str(k):v for k,v in counts.items() if v!=1}
    bad=[]
    for i,r in enumerate(rows,1):
      for m in ('pobl_10','rauc','apfd','auc_roc'):
       try:
        v=float(r[m])
        if not math.isfinite(v):bad.append({'row':i,'metric':m,'value':r[m]})
       except Exception:bad.append({'row':i,'metric':m,'value':r.get(m)})
      try:
       if int(float(r.get('n_faults',0)))<=0:bad.append({'row':i,'metric':'n_faults','value':r.get('n_faults')})
      except Exception:bad.append({'row':i,'metric':'n_faults','value':r.get('n_faults')})
    report={'input_csv':str(p),'expected_runs':len(expected),'observed_rows':len(rows),'unique_observed_runs':len(observed),
            'missing_runs':[list(x) for x in missing],'unexpected_runs':[list(x) for x in unexpected],
            'duplicates':duplicates,'invalid_metrics':bad,'complete':not missing and not unexpected and not duplicates and not bad}
    out=Path(cfg['output_root'])/'FINAL_RESULTS'/'completeness_check.json';save_json(report,out)
    print(json.dumps(report,indent=2,ensure_ascii=False));print('REPORT:',out)
    if not report['complete']:raise SystemExit(2)
if __name__=='__main__':main()
