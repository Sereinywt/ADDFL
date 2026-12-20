#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse,shutil,json,datetime
from pathlib import Path
from src.common import load_config,save_json

def main():
    ap=argparse.ArgumentParser(description='Freeze a read-only copy of final revision result tables and reports.')
    ap.add_argument('--config',default='config/revision_config.json');ap.add_argument('--tag',default=None);a=ap.parse_args()
    cfg=load_config(a.config);root=Path(cfg['output_root']);tag=a.tag or datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    src_tables=root/'tables';dest=root/'FINAL_RESULTS'/tag
    if dest.exists():raise FileExistsError(f'{dest} already exists; choose another --tag.')
    dest.mkdir(parents=True)
    copied=[]
    for p in src_tables.glob('*'):
        if p.is_file() and p.suffix.lower() in ('.csv','.json','.xlsx'):
            q=dest/'tables'/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);copied.append(str(q))
    for sub in ('audit','verification','diagnostics','real_world'):
        p=root/sub
        if p.exists():
            q=dest/sub;shutil.copytree(p,q,dirs_exist_ok=True)
            copied.append(str(q))
    manifest={'tag':tag,'created_at':datetime.datetime.now().isoformat(timespec='seconds'),
              'source_output_root':str(root),'copied_items':copied,
              'note':'Frozen copy of experiment outputs; original raw outputs remain unchanged.'}
    save_json(manifest,dest/'freeze_manifest.json')
    print('FROZEN:',dest);print('ITEMS:',len(copied))
if __name__=='__main__':main()
