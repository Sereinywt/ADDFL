#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare real human-noise CIFAR-100N for an existing ADDFL CIFAR-100 setup.

Only official PyTorch/Python-order CIFAR-100_human.pt is supported.
The original clean PNGs must have the zero-padded original sample index as basename,
as created by ADDFL_CIFAR100_prepare.py.

No clean-label information is used in the observed-label training folders; clean
labels are used only here to audit index alignment and create evaluation ground truth.
"""
import argparse
import json
import os
import pickle
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch


def load_reference_labels(archive):
    with tarfile.open(str(archive), 'r:gz') as tf:
        member = next((m for m in tf.getmembers() if m.name.rstrip('/').endswith('cifar-100-python/train')), None)
        if member is None:
            raise RuntimeError('CIFAR-100 train entry not found in archive')
        stream = tf.extractfile(member)
        if stream is None:
            raise RuntimeError('Cannot open train member')
        data = pickle.load(stream, encoding='bytes')
        raw_labels = data[b'fine_labels']
    a = np.asarray(raw_labels, dtype=np.int64).reshape(-1)
    if a.shape != (50000,) or a.min() < 0 or a.max() > 99:
        raise RuntimeError('Original CIFAR100 labels are invalid')
    return a


def load_human_labels(ptfile):
    # Official source only: PyTorch .pt files may use pickle; never load untrusted files.
    try:
        obj = torch.load(str(ptfile), map_location='cpu', weights_only=False)
    except TypeError:
        obj = torch.load(str(ptfile), map_location='cpu')
    if not isinstance(obj, dict) or not {'clean_label', 'noisy_label'}.issubset(obj):
        raise RuntimeError('Expected clean_label and noisy_label in official CIFAR-100_human.pt')
    result = {}
    for name in ('clean_label', 'noisy_label'):
        x = obj[name]
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        if x.shape != (50000,):
            raise RuntimeError(f'{name} shape {x.shape}; expected 50000')
        if not np.all(np.isfinite(x)) or not np.all((x >= 0) & (x <= 99)) or not np.all(x == x.astype(np.int64)):
            raise RuntimeError(f'Invalid {name} values')
        result[name] = x.astype(np.int64)
    return result['clean_label'], result['noisy_label']


def link_or_copy(src, dst):
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))


def main():
    p = argparse.ArgumentParser(description='Prepare ADDFL CIFAR-100N human label noise dataset')
    p.add_argument('--human-pt', required=True, help='Official data/CIFAR-100_human.pt (PyTorch order)')
    p.add_argument('--archive', default='/root/autodl-pub/cifar-100/cifar-100-python.tar.gz',
                   help='Original CIFAR-100 Python archive, used to verify index alignment')
    p.add_argument('--root', default='dataset', help='Root of existing ADDFL data')
    p.add_argument('--out-subdir', default='RealLabelNoise', help='Independent noise directory name')
    p.add_argument('--dry-run', action='store_true', help='Validate input, print stats; no files created')
    args = p.parse_args()
    pt = Path(args.human_pt)
    archive = Path(args.archive)
    root = Path(args.root)
    cleanroot = root / 'OriginalTrainData' / 'CIFAR100' / 'train'
    outputparent = root / args.out_subdir / 'CIFAR100'
    dst = outputparent / 'train'
    if not pt.is_file():
        p.error('Human label file missing: ' + str(pt))
    if not archive.is_file():
        p.error('Original CIFAR100 archive missing: ' + str(archive))
    if not cleanroot.is_dir():
        p.error('Clean PNG directory missing: ' + str(cleanroot))
    if dst.exists() or outputparent.exists():
        p.error('Refusing to overwrite existing output: ' + str(outputparent))

    original = load_reference_labels(archive)
    human_clean, human_noisy = load_human_labels(pt)
    mismatch = np.flatnonzero(original != human_clean)
    if len(mismatch):
        raise RuntimeError(f'Label order mismatch at {len(mismatch)} indices; first idx={mismatch[0]}, '
                           'not safe to proceed. Use the official CIFAR-100_human.pt, not TensorFlow ordered labels.')
    fault = (human_clean != human_noisy)
    count = int(fault.sum())
    print(f'[OK] Human clean labels match all {len(original)} original CIFAR-100 Python-order labels', flush=True)
    print(f'[INFO] Real human-label disagreements: {count}/50000 = {100*count/50000:.3f}%', flush=True)
    print(f'[INFO] Distinct observed classes: {len(np.unique(human_noisy))}', flush=True)

    # Strictly validate existence for every source; abort before writing.
    for i, label in enumerate(original):
        src = cleanroot / str(int(label)) / f'{i:05d}.png'
        if not src.is_file():
            raise RuntimeError('Missing source PNG, index alignment unsafe: ' + str(src))
    if args.dry_run:
        print('[OK] Dry-run succeeded; no output was created.')
        return

    outputparent.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.cifar100n-build-', dir=str(outputparent.parent)))
    try:
        train = temporary / 'train'
        for c in range(100):
            (train / str(c)).mkdir(parents=True)
        mapping = {}
        for i, (clean, noisy, flagged) in enumerate(zip(human_clean, human_noisy, fault)):
            fname = f'{i:05d}.png'
            src = cleanroot / str(int(clean)) / fname
            target = train / str(int(noisy)) / fname
            link_or_copy(src, target)
            mapping[fname] = int(flagged)
            if (i + 1) % 10000 == 0:
                print('[INFO] Linked images:', i + 1, flush=True)
        with (train / 'name2isfault.json').open('w', encoding='utf8') as f:
            json.dump(mapping, f, separators=(',', ':'))
        manifest = {
            'dataset': 'CIFAR-100N',
            'label_source': 'UCSC-REAL/cifar-10-100n/data/CIFAR-100_human.pt',
            'label_order': 'CIFAR-100 Python/PyTorch original training index',
            'fault_definition': 'human noisy_label differs from reference clean_label',
            'n_samples': len(original),
            'n_faults': count,
            'noise_rate': count / len(original),
            'human_clean_label_used_for_model_training': False,
            'observed_labels': 'folder names',
        }
        with (temporary / 'metadata.json').open('w', encoding='utf8') as f:
            json.dump(manifest, f, indent=2)
        # Commit only after all files are built; no original data overwritten.
        temporary.rename(outputparent)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print('[OK] Real-label noisy folder:', dst, flush=True)
    print('[OK] Ground truth (for evaluation only):', dst / 'name2isfault.json', flush=True)
    print('[OK] Original clean data and previous CIFAR100 runs untouched.', flush=True)


if __name__ == '__main__':
    main()
