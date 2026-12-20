#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADDFL Phase-1 isolated implementation.

This file is intentionally separate from the original adversarial.py.
It keeps the original ADDFL feature layout and ranking strategy while fixing
Clean/Adv model separation, PGD bounds for normalized inputs, synthetic proxy
feature construction, and cache/output isolation.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import random
import sys
import types
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest


# The add-on is placed beside the existing ADDFL project. Reuse the user's
# existing utils/models.py; do not ship or overwrite it.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _load_existing_model_zoo():
    try:
        from utils import models as _model_zoo
        return _model_zoo
    except ModuleNotFoundError as exc:
        # WaveMix is unrelated to the Phase-1 CNN experiments. Some ADDFL
        # environments do not install it; provide import-only placeholders.
        if exc.name != "wavemix":
            raise
        _stub = types.ModuleType("wavemix")
        class _UnavailableWaveMixBlock(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                raise ModuleNotFoundError(
                    "WaveMix is required only for WaveMix models, not Phase-1 LeNet/ResNet runs."
                )
            def forward(self, x):
                raise ModuleNotFoundError("WaveMix is not installed.")
        for _name in ("Level1Waveblock", "Level2Waveblock", "Level3Waveblock", "Level4Waveblock"):
            setattr(_stub, _name, _UnavailableWaveMixBlock)
        sys.modules["wavemix"] = _stub
        from utils import models as _model_zoo
        return _model_zoo

model_zoo = _load_existing_model_zoo()


class FolderClassDataset(Dataset):
    """Small image-folder dataset used only by this add-on.

    It mirrors the image-folder behavior needed by ADDFL Phase-1 and avoids
    copying or changing the user's existing utils/dataset.py.
    """
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(self, root, classes_path, transform=None, image_size=None,
                 image_set="", data_s=None, **kwargs):
        self.root = str(root)
        if image_set and not self.root.rstrip("/").endswith(str(image_set)):
            self.root = os.path.join(self.root, str(image_set))
        self.transform = transform
        self.image_size = tuple(image_size) if image_size is not None else None
        with open(classes_path, "r", encoding="utf-8") as f:
            self.classes = json.load(f)
        self.class_names = sorted(self.classes, key=lambda k: int(self.classes[k]))
        self.datalist = []
        for class_name in self.class_names:
            class_dir = os.path.join(self.root, class_name)
            if data_s is not None and class_name in data_s:
                relpaths = list(data_s[class_name])
            elif os.path.isdir(class_dir):
                relpaths = sorted(
                    os.path.join(class_name, name)
                    for name in os.listdir(class_dir)
                    if os.path.isfile(os.path.join(class_dir, name))
                    and Path(name).suffix.lower() in self.IMAGE_EXTENSIONS
                )
            else:
                relpaths = []
            self.datalist.extend(
                (str(relpath).replace("\\", "/"), int(self.classes[class_name]))
                for relpath in relpaths
            )
        if not self.datalist:
            raise RuntimeError(f"No image files found under class folders: {self.root}")

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, index):
        relpath, label = self.datalist[index]
        full_path = os.path.join(self.root, relpath)
        channels = int(self.image_size[2]) if self.image_size and len(self.image_size) == 3 else 3
        mode = "L" if channels == 1 else "RGB"
        with Image.open(full_path) as source:
            image = source.convert(mode)
            if self.image_size and len(self.image_size) >= 2:
                height, width = int(self.image_size[0]), int(self.image_size[1])
                resampling = getattr(Image, "Resampling", Image)
                image = image.resize((width, height), resample=resampling.BILINEAR)
            if self.transform is not None:
                image = self.transform(image)
            else:
                arr = np.asarray(image)
                if arr.ndim == 2:
                    arr = arr[:, :, None]
                image = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
        return image, int(label), relpath


def dataset(root, classes_path, transform=None, image_size=None, image_set="train",
            specific_label=None, ignore_list=None, data_s=None, **kwargs):
    """Compatibility wrapper with the signature used by the existing ADDFL code."""
    ds = FolderClassDataset(
        root=root, classes_path=classes_path, transform=transform,
        image_size=image_size, image_set=image_set, data_s=data_s
    )
    if specific_label is not None:
        class_id = int(ds.classes[specific_label])
        ds.datalist = [item for item in ds.datalist if item[1] == class_id]
    if ignore_list:
        ignored = set(ignore_list)
        ds.datalist = [item for item in ds.datalist if item[0] not in ignored]
    return ds


def safe_torch_load(path, map_location="cpu"):
    """Load trusted local checkpoints, including legacy transform objects."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older PyTorch
        return torch.load(path, map_location=map_location)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_data_s_from_folder(root: str, class_path: str) -> Dict[str, List[str]]:
    """Collect image paths under class folders, excluding metadata files."""
    import glob

    with open(class_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)
    class_names = sorted(class_map.keys(), key=lambda k: int(class_map[k]))
    data_s = {}
    for cname in class_names:
        class_dir = os.path.join(root, cname)
        if not os.path.isdir(class_dir):
            data_s[cname] = []
            continue
        paths = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
            paths.extend(glob.glob(os.path.join(class_dir, ext)))
        data_s[cname] = [os.path.join(cname, os.path.basename(p)) for p in sorted(paths)]
    n = sum(len(v) for v in data_s.values())
    if n == 0:
        raise RuntimeError(f"No images found under feature/training root: {root}")
    print(f"[DATA] {root}: {n} images across {len(class_names)} classes")
    return data_s


class AdversarialPhase1:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(
            args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        with open(args.class_path, "r", encoding="utf-8") as f:
            self.class_map = json.load(f)
        self.class_names = sorted(self.class_map.keys(), key=lambda k: int(self.class_map[k]))
        self.class_num = len(self.class_names)
        class_ids = sorted(int(v) for v in self.class_map.values())
        if class_ids != list(range(self.class_num)):
            raise ValueError(f"Class IDs must be contiguous 0..{self.class_num - 1}; got {class_ids}")
        if self.class_num < 2:
            raise ValueError("Classification experiments require at least two classes.")

        self.modelargs = safe_torch_load(args.model_args, map_location="cpu")
        if not isinstance(self.modelargs, dict):
            raise TypeError("model_args file must contain a dictionary.")
        self.transform = self.modelargs.get("transform", None)
        self.image_size = ast.literal_eval(args.image_size) if isinstance(args.image_size, str) else args.image_size
        if self.image_size is None or len(self.image_size) != 3:
            raise ValueError("image_size must be a tuple/list (height, width, channels).")

        self.output_dir = Path(args.output_dir).resolve()
        self.model_cache_dir = Path(args.model_cache_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)

        self.image_list: List[str] = []
        self.gt_list: List[int] = []
        self.model_clean = None
        self.model_adv = None

    def _build_model(self):
        name = self.args.model_name
        ds = self.args.dataset_name.upper()
        if name == "ResNet18":
            if ds == "CIFAR10":
                model_class = model_zoo.ResNet18_CIFAR
            elif ds in ("KMNIST", "EMNIST", "MNIST"):
                model_class = model_zoo.ResNet18_EMNIST
            else:
                raise ValueError(f"No ResNet18 mapping configured for dataset {ds}.")
        else:
            if not hasattr(model_zoo, name):
                raise ValueError(f"Unknown model_name={name} in utils/models.py")
            model_class = getattr(model_zoo, name)

        # Only pass constructor arguments accepted by the selected model.
        import inspect
        signature = inspect.signature(model_class.__init__)
        valid = set(signature.parameters) - {"self"}
        raw = dict(self.modelargs)
        
        # Automatically match grayscale ResNet18 stem to the clean checkpoint.
        if name == "ResNet18" and ds in ("KMNIST", "EMNIST", "MNIST"):

            if not hasattr(self, "_gray_resnet18_stem"):

                ckpt_path = getattr(self.args, "model_clean_path", None)

                if not ckpt_path or not os.path.isfile(ckpt_path):
                    raise FileNotFoundError(
                        f"ResNet18 clean checkpoint not found: {ckpt_path}"
                    )

                checkpoint = safe_torch_load(
                    ckpt_path, map_location="cpu"
                )

                state = self._extract_state_dict(checkpoint)

                candidates = [
                    (k, v) for k, v in state.items()
                    if k.endswith("conv1.weight")
                    and torch.is_tensor(v)
                    and v.ndim == 4
                ]

                if not candidates:
                    raise RuntimeError(
                        "Cannot find ResNet18 conv1.weight in checkpoint."
                    )

                conv_key, conv_weight = min(
                    candidates, key=lambda kv: kv[0].count(".")
                )

                if conv_weight.shape[1] != 1:
                    raise RuntimeError(
                        f"Expected grayscale ResNet18, got {conv_weight.shape}"
                    )

                kernel = tuple(conv_weight.shape[-2:])

                if kernel == (7, 7):
                    stem = "imagenet"
                elif kernel == (3, 3):
                    stem = "cifar"
                else:
                    raise RuntimeError(
                        f"Unsupported ResNet18 conv1 kernel: {kernel}"
                    )

                self._gray_resnet18_stem = stem

                print(
                    f"[MODEL ARCH] checkpoint={ckpt_path} "
                    f"| conv1={tuple(conv_weight.shape)} "
                    f"| selected_stem={stem}"
                )

            if "stem" not in valid:
                raise RuntimeError(
                    "ResNet18_EMNIST must support stem='imagenet'/'cifar'."
                )

            raw["stem"] = self._gray_resnet18_stem

        for key in ("optimizer", "scheduler", "transform", "loss_fn", "criterion", "augmentation"):
            raw.pop(key, None)
        kwargs = {k: v for k, v in raw.items() if k in valid}
        for key in ("num_classes", "n_classes", "out_dim", "num_outputs", "classes"):
            if key in valid:
                kwargs[key] = self.class_num
                break
        model = model_class(**kwargs)
        return model.to(self.device)

    @staticmethod
    def _extract_state_dict(checkpoint):
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    checkpoint = checkpoint[key]
                    break
        if not isinstance(checkpoint, dict):
            raise TypeError("Checkpoint does not contain a state_dict.")
        cleaned = {}
        for key, value in checkpoint.items():
            new_key = key[7:] if key.startswith("module.") else key
            cleaned[new_key] = value
        return cleaned

    def _load_clean_model(self):
        if not os.path.isfile(self.args.model_clean_path):
            raise FileNotFoundError(f"Clean checkpoint not found: {self.args.model_clean_path}")
        model = self._build_model()
        state = self._extract_state_dict(safe_torch_load(self.args.model_clean_path, map_location=self.device))
        incompatible = model.load_state_dict(state, strict=not self.args.allow_partial_checkpoint)
        if self.args.allow_partial_checkpoint:
            if incompatible.missing_keys or incompatible.unexpected_keys:
                print("[WARN] partial checkpoint load:", incompatible)
        model.eval()
        return model

    def _normalization_tensors(self, channels: int, dtype, device):
        mean = torch.zeros(channels, dtype=dtype, device=device)
        std = torch.ones(channels, dtype=dtype, device=device)
        transforms = getattr(self.transform, "transforms", [self.transform])
        for transform in transforms:
            if transform is not None and transform.__class__.__name__ == "Normalize":
                m = torch.as_tensor(transform.mean, dtype=dtype, device=device)
                s = torch.as_tensor(transform.std, dtype=dtype, device=device)
                if m.numel() == 1 and channels > 1:
                    m = m.repeat(channels)
                if s.numel() == 1 and channels > 1:
                    s = s.repeat(channels)
                if m.numel() != channels or s.numel() != channels:
                    raise ValueError(
                        f"Normalize channels ({m.numel()}) do not match input channels ({channels})."
                    )
                mean, std = m, s
        return mean.view(1, channels, 1, 1), std.view(1, channels, 1, 1)

    def pgd_attack(self, model, images, labels, epsilon=0.03, alpha=0.007, iters=7):
        """PGD in raw [0,1] pixel units, with bounds mapped to normalized space."""
        original = images.detach()
        channels = original.shape[1]
        mean, std = self._normalization_tensors(channels, original.dtype, original.device)
        eps = epsilon / std
        step = alpha / std
        lower = (0.0 - mean) / std
        upper = (1.0 - mean) / std

        was_training = model.training
        model.eval()  # avoid updating BN statistics during attack generation
        adv = original.clone().detach()
        for _ in range(int(iters)):
            adv.requires_grad_(True)
            logits = model(adv)
            loss = F.cross_entropy(logits, labels)
            grad = torch.autograd.grad(loss, adv, retain_graph=False, create_graph=False)[0]
            adv = adv.detach() + step * grad.sign()
            delta = torch.maximum(torch.minimum(adv - original, eps), -eps)
            adv = original + delta
            adv = torch.maximum(torch.minimum(adv, upper), lower).detach()
        model.train(was_training)
        return adv

    def adv_train(self, clean_model, data_loader, attack_steps=7):
        """
        Freeze BN running statistics while keeping
        BN affine parameters (gamma and beta) trainable.
        """
    
        model_adv = copy.deepcopy(clean_model).to(self.device)
    
        # All parameters remain trainable, including BN affine parameters.
        for p in model_adv.parameters():
            p.requires_grad_(True)
    
        # Freeze only BN running statistics.
        def freeze_bn_stats(module):
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    
        model_adv.train()
        model_adv.apply(freeze_bn_stats)
    
        optimizer = torch.optim.SGD(
            model_adv.parameters(),
            lr=self.args.adv_lr,
            momentum=0.9
        )
    
        criterion = nn.CrossEntropyLoss(reduction="none")
    
        # Record original BN running statistics.
        bn_before = {
            name: value.detach().clone()
            for name, value in model_adv.named_buffers()
            if name.endswith(("running_mean", "running_var"))
        }
    
        bn_params = sum(
            p.numel()
            for module in model_adv.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
            for p in (module.weight, module.bias)
            if p is not None and p.requires_grad
        )
    
        print(
            f"[ADV CONFIG] BN statistics=frozen; "
            f"BN affine=trainable; "
            f"BN affine parameters={bn_params:,}"
        )
    
        for epoch in range(self.args.adv_epochs):
    
            model_adv.train()
            model_adv.apply(freeze_bn_stats)
    
            total_loss = 0.0
            seen = 0
    
            for images, labels, _ in data_loader:
    
                images = images.to(self.device)
                labels = labels.to(self.device).long()
    
                with torch.no_grad():
                    initial_logits = model_adv(images)
                    initial_losses = criterion(
                        initial_logits, labels
                    )
    
                    weights = torch.where(
                        initial_losses < 2.0,
                        torch.ones_like(initial_losses),
                        0.3 * torch.ones_like(initial_losses)
                    )
    
                adv_images = self.pgd_attack(
                    model_adv,
                    images,
                    labels,
                    epsilon=self.args.pgd_epsilon,
                    alpha=self.args.pgd_alpha,
                    iters=attack_steps
                )
    
                # Restore BN eval mode after PGD.
                model_adv.apply(freeze_bn_stats)
    
                logits_adv = model_adv(adv_images)
    
                loss = (
                    criterion(logits_adv, labels) * weights
                ).mean()
    
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    
                total_loss += loss.detach().item() * labels.size(0)
                seen += labels.size(0)
    
            print(
                f"[ADV] epoch {epoch + 1}/"
                f"{self.args.adv_epochs} "
                f"loss={total_loss / max(seen, 1):.6f}"
            )
    
        # Verify BN running statistics were not changed.
        bn_after = dict(model_adv.named_buffers())
    
        max_bn_change = max(
            (
                (bn_after[name] - value).abs().max().item()
                for name, value in bn_before.items()
            ),
            default=0.0
        )
    
        print(f"[BN CHECK] max_running_stat_change={max_bn_change:.12f}")
    
        model_adv.eval()
    
        return model_adv

    @staticmethod
    def _entropy(prob):
        return -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=1, keepdim=True)

    def _features_from_batch(self, model_clean, model_adv, images, labels):
        logits_clean = model_clean(images)
        logits_adv = model_adv(images)
        prob_clean = torch.softmax(logits_clean, dim=1)
        prob_adv = torch.softmax(logits_adv, dim=1)
        labels = labels.long()
        onehot = F.one_hot(labels, num_classes=self.class_num).float()

        loss_clean = F.cross_entropy(logits_clean, labels, reduction="none").unsqueeze(1)
        loss_adv = F.cross_entropy(logits_adv, labels, reduction="none").unsqueeze(1)
        entropy_clean = self._entropy(prob_clean)
        entropy_adv = self._entropy(prob_adv)
        conf_clean = prob_clean.max(dim=1, keepdim=True).values
        conf_adv = prob_adv.max(dim=1, keepdim=True).values
        diff_prob = torch.linalg.vector_norm(prob_clean - prob_adv, ord=2, dim=1, keepdim=True)
        diff_loss = loss_adv - loss_clean
        diff_entropy = entropy_adv - entropy_clean
        diff_conf = conf_adv - conf_clean
        pred_equal = (prob_clean.argmax(1) == prob_adv.argmax(1)).float().unsqueeze(1)

        feature = torch.cat(
            [prob_clean, onehot, prob_adv,
             loss_clean, loss_adv, entropy_clean, entropy_adv,
             conf_clean, conf_adv, diff_prob, diff_loss,
             diff_entropy, diff_conf, pred_equal], dim=1
        )
        return feature, prob_clean, prob_adv

    def _load_feature_dataset(self):
        root = self.args.feature_root or self.args.train_noisy_root
        data_s = build_data_s_from_folder(root, self.args.class_path)
        ds = dataset(
            root=root,
            classes_path=self.args.class_path,
            transform=self.transform,
            image_size=self.image_size,
            image_set="",
            data_s=data_s,
        )
        loader = DataLoader(
            ds, batch_size=self.args.batch_size, shuffle=False,
            num_workers=self.args.num_workers, pin_memory=(self.device.type == "cuda"),
        )
        return ds, loader

    def _load_or_train_adv(self, model_clean):
        clean_cache = self.model_cache_dir / "model_clean.pth"
        adv_cache = self.model_cache_dir / "model_adv.pth"
        torch.save(model_clean.state_dict(), clean_cache)
        if self.args.reuse_model_cache and adv_cache.is_file():
            model_adv = self._build_model()
            state = self._extract_state_dict(safe_torch_load(adv_cache, map_location=self.device))
            model_adv.load_state_dict(state, strict=True)
            model_adv.eval()
            print(f"[CACHE] Reused isolated Adv checkpoint: {adv_cache}")
        else:
            noisy_data_s = build_data_s_from_folder(self.args.train_noisy_root, self.args.class_path)
            noisy_ds = dataset(
                root=self.args.train_noisy_root,
                classes_path=self.args.class_path,
                transform=self.transform,
                image_size=self.image_size,
                image_set="",
                data_s=noisy_data_s,
            )
            generator = torch.Generator().manual_seed(self.args.seed)
            noisy_loader = DataLoader(
                noisy_ds, batch_size=self.args.batch_size, shuffle=True,
                num_workers=self.args.num_workers,
                pin_memory=(self.device.type == "cuda"), generator=generator,
            )
            model_adv = self.adv_train(model_clean, noisy_loader, attack_steps=self.args.attack_steps)
            torch.save(model_adv.state_dict(), adv_cache)
        return model_adv

    def Feature_Summary(self):
        t0 = time.time()
        model_clean = self._load_clean_model()
        clean_before = [p.detach().clone() for p in model_clean.parameters()]
        clean_state_before = {k: v.detach().clone() for k, v in model_clean.state_dict().items()}
        model_adv = self._load_or_train_adv(model_clean)

        clean_change = max(
            (p.detach() - before).abs().max().item()
            for p, before in zip(model_clean.parameters(), clean_before)
        )
        clean_state_change = max(
            (v.detach() - clean_state_before[k]).abs().max().item()
            for k, v in model_clean.state_dict().items()
        )
        parameter_l2 = float(sum(
            (p.detach() - q.detach()).pow(2).sum().item()
            for p, q in zip(model_clean.parameters(), model_adv.parameters())
        ) ** 0.5)
        if clean_change > 1e-10 or clean_state_change > 1e-10:
            raise RuntimeError(
                "Clean model state was modified during Adv training: "
                f"parameter_change={clean_change}, state_change={clean_state_change}"
            )
        if parameter_l2 <= 1e-10:
            raise RuntimeError("Clean and Adv checkpoints are identical; refusing to continue.")

        feature_ds, feature_loader = self._load_feature_dataset()
        all_features, all_paths, all_labels = [], [], []
        disagreement, prob_l2, total = 0, 0.0, 0
        model_clean.eval()
        model_adv.eval()
        with torch.no_grad():
            for images, labels, paths in feature_loader:
                images = images.to(self.device)
                labels = labels.to(self.device).long()
                feature, prob_clean, prob_adv = self._features_from_batch(
                    model_clean, model_adv, images, labels
                )
                all_features.append(feature.cpu().numpy())
                all_labels.extend(labels.cpu().tolist())
                if isinstance(paths, (tuple, list)):
                    all_paths.extend([str(p).replace("\\", "/") for p in paths])
                else:
                    all_paths.extend([str(paths)])
                disagreement += int((prob_clean.argmax(1) != prob_adv.argmax(1)).sum().item())
                prob_l2 += float(torch.linalg.vector_norm(prob_clean - prob_adv, ord=2, dim=1).sum().item())
                total += labels.size(0)

        features = np.concatenate(all_features, axis=0).astype(np.float32)
        labels_np = np.asarray(all_labels, dtype=np.int64)
        expected_dim = 3 * self.class_num + 11
        if features.ndim != 2 or features.shape[1] != expected_dim:
            raise RuntimeError(
                f"Feature dimension mismatch: got {features.shape}, expected (*,{expected_dim})."
            )
        if len(all_paths) != len(features) or len(labels_np) != len(features):
            raise RuntimeError("Feature/path/label counts do not match.")

        random_index = []
        clean_prob = features[:, :self.class_num]
        for cls in range(self.class_num):
            idx = np.where(labels_np == cls)[0]
            if len(idx) == 0:
                raise RuntimeError(f"Feature pool has no samples for class id {cls}.")
            chosen = idx[np.argmax(clean_prob[idx, cls])]
            random_index.append(int(chosen))

        self.image_list = all_paths
        self.gt_list = labels_np.tolist()
        self.model_clean = model_clean
        self.model_adv = model_adv

        self._save_json("full_Feature.json", features.tolist())
        self._save_json("image_list.json", self.image_list)
        self._save_json("gt_list.json", self.gt_list)
        onehot = np.eye(self.class_num, dtype=np.float32)[labels_np]
        self._save_json("gt_one_hot_list.json", onehot.tolist())
        self._save_json("random_index.json", random_index)

        diagnostics = {
            "clean_parameter_change_max_abs": float(clean_change),
            "clean_state_change_max_abs": float(clean_state_change),
            "clean_adv_parameter_l2": parameter_l2,
            "prediction_disagreement_rate": float(disagreement / max(total, 1)),
            "mean_probability_l2": float(prob_l2 / max(total, 1)),
            "num_feature_samples": int(total),
            "feature_dimension": int(features.shape[1]),
            "num_classes": int(self.class_num),
            "feature_root": os.path.abspath(self.args.feature_root or self.args.train_noisy_root),
            "training_root": os.path.abspath(self.args.train_noisy_root),
        }
        self._save_json("model_diagnostics.json", diagnostics)
        elapsed = time.time() - t0
        print("[FEATURE] shape=", features.shape)
        print("[MODEL CHECK]", json.dumps(diagnostics, ensure_ascii=False, indent=2))
        return features, elapsed

    def _save_json(self, filename, data):
        path = self.output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _normalise_raw_proxy(self, raw):
        channels = raw.shape[1]
        mean, std = self._normalization_tensors(channels, raw.dtype, raw.device)
        return (raw - mean) / std

    def getrandomfeature(self, model, model_adv, proxy_type="uniform", proxy_per_class=1):
        """Generate proxy feature rows from actual model responses (never sampled statistics)."""
        rows = []
        rng = np.random.default_rng(self.args.seed)

        if proxy_type == "real_flip":
            real_proxy_root = self.args.proxy_real_root or self.args.test_root
            clean_data_s = build_data_s_from_folder(real_proxy_root, self.args.class_path)
            clean_ds = dataset(
                root=real_proxy_root,
                classes_path=self.args.class_path,
                transform=self.transform,
                image_size=self.image_size,
                image_set="",
                data_s=clean_data_s,
            )
            for cls in range(self.class_num):
                indices = [i for i, (_, label) in enumerate(clean_ds.datalist) if int(label) == cls]
                if not indices:
                    raise RuntimeError(f"No clean reference images for class {cls}.")
                chosen = rng.choice(indices, size=proxy_per_class, replace=(len(indices) < proxy_per_class))
                batch = [clean_ds[int(i)] for i in chosen]
                images = torch.stack([item[0] for item in batch]).to(self.device)
                # Deliberately assign a wrong pseudo-label to a real clean image.
                pseudo = torch.full(
                    (len(batch),), (cls + 1) % self.class_num,
                    dtype=torch.long, device=self.device
                )
                with torch.no_grad():
                    feat, _, _ = self._features_from_batch(model, model_adv, images, pseudo)
                rows.append(feat.cpu().numpy())
            return np.concatenate(rows, axis=0).astype(np.float32)

        channels = int(self.image_size[2])
        height, width = int(self.image_size[0]), int(self.image_size[1])
        generator = torch.Generator(device="cpu").manual_seed(self.args.seed)
        for cls in range(self.class_num):
            shape = (proxy_per_class, channels, height, width)
            if proxy_type == "uniform":
                raw = torch.rand(shape, generator=generator)
            elif proxy_type == "gaussian":
                raw = (0.5 + 0.2 * torch.randn(shape, generator=generator)).clamp(0.0, 1.0)
            else:
                raise ValueError(f"Unsupported proxy_type={proxy_type}")
            images = self._normalise_raw_proxy(raw.to(self.device))
            pseudo = torch.full((proxy_per_class,), cls, dtype=torch.long, device=self.device)
            with torch.no_grad():
                feat, _, _ = self._features_from_batch(model, model_adv, images, pseudo)
            rows.append(feat.cpu().numpy())
        return np.concatenate(rows, axis=0).astype(np.float32)

    def Iteration(self, features):
        t0 = time.time()
        features = np.asarray(features, dtype=np.float32)
        random_index = self._load_json("random_index.json")
        if len(random_index) != self.class_num:
            raise RuntimeError(
                f"Expected one clean reference sample per class ({self.class_num}), got {len(random_index)}."
            )
        reference = features[np.asarray(random_index, dtype=np.int64)]
        proxy_type = self.args.proxy_type

        if proxy_type == "proxy_free":
            detector = IsolationForest(
                n_estimators=300,
                contamination="auto",
                random_state=self.args.seed,
                n_jobs=-1,
            )
            detector.fit(reference)
            scores = -detector.decision_function(features)
            print("[RANK] Proxy-free baseline: IsolationForest trained on selected clean references.")
        else:
            proxy = self.getrandomfeature(
                self.model_clean, self.model_adv,
                proxy_type=proxy_type,
                proxy_per_class=self.args.proxy_per_class,
            )
            if reference.shape[1] != proxy.shape[1] or proxy.shape[1] != features.shape[1]:
                raise RuntimeError(
                    f"Feature dimensions differ: reference={reference.shape}, proxy={proxy.shape}, all={features.shape}"
                )
            train_x = np.concatenate([reference, proxy], axis=0)
            train_y = np.concatenate([
                np.zeros(len(reference), dtype=np.int64),
                np.ones(len(proxy), dtype=np.int64),
            ])
            clf = LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced",
                random_state=self.args.seed,
            )
            clf.fit(train_x, train_y)
            scores = clf.predict_proba(features)[:, 1]
            print(
                f"[RANK] LogisticRegression: real references={len(reference)}, "
                f"proxy samples={len(proxy)}, proxy_type={proxy_type}"
            )

        order = np.argsort(-scores)
        sorted_paths = [self.image_list[int(i)] for i in order]
        sorted_scores = scores[order].astype(float).tolist()
        sorted_pairs = [[p, float(s)] for p, s in zip(sorted_paths, sorted_scores)]
        self._save_json("noManual_results_list.json", sorted_paths)
        self._save_json("noManual_sorted_score_list.json", sorted_pairs)
        self._save_json("ranking_scores.json", scores.astype(float).tolist())
        self._save_json("ranking_order.npy.json", order.astype(int).tolist())
        print(f"[RANK] completed in {time.time() - t0:.2f}s; ranked {len(sorted_paths)} samples")
        return sorted_paths, sorted_pairs

    def _load_json(self, filename):
        with open(self.output_dir / filename, "r", encoding="utf-8") as f:
            return json.load(f)

    def run(self):
        seed_everything(self.args.seed)
        start = time.time()
        features, feature_time = self.Feature_Summary()
        _, sorted_pairs = self.Iteration(features)
        total_time = time.time() - start
        time_info = {
            "feature_extraction_and_adv_training_s": float(feature_time),
            "ranking_s": float(total_time - feature_time),
            "total_s": float(total_time),
        }
        self._save_json("phase1_time.json", time_info)
        config = vars(self.args).copy()
        config["resolved_device"] = str(self.device)
        config["resolved_output_dir"] = str(self.output_dir)
        config["resolved_model_cache_dir"] = str(self.model_cache_dir)
        self._save_json("run_config.json", config)
        print(f"[DONE] output_dir={self.output_dir}")
        return sorted_pairs


def default_paths(args):
    root = Path(args.data_root).resolve()
    ds = args.dataset_name
    local_config = ADDON_DIR / "configs"
    if not args.class_path:
        candidate = root / f"{ds.lower()}_classes.json"
        if candidate.is_file():
            args.class_path = str(candidate)
        elif (local_config / f"{ds.lower()}_classes.json").is_file():
            args.class_path = str(local_config / f"{ds.lower()}_classes.json")
        else:
            args.class_path = str(candidate)
    if not args.model_args:
        phase1_transform = None
        if ds == "CIFAR10" and args.model_name == "ResNet18":
            phase1_transform = local_config / "cifar10_model_args_phase1.pth"
        elif ds == "KMNIST" and args.model_name == "ResNet18":
            phase1_transform = local_config / "kmnist_model_args_resnet18_phase1.pth"
        candidate = root / f"{ds.lower()}_model_args.pth"
        if phase1_transform is not None and phase1_transform.is_file():
            args.model_args = str(phase1_transform)
        elif candidate.is_file():
            args.model_args = str(candidate)
        elif (local_config / f"{ds.lower()}_model_args.pth").is_file():
            args.model_args = str(local_config / f"{ds.lower()}_model_args.pth")
        else:
            args.model_args = str(candidate)
    if not args.train_clean_root:
        args.train_clean_root = str(root / "OriginalTrainData" / ds / "train")
    if not args.train_noisy_root:
        args.train_noisy_root = str(root / args.noise_type / ds / "train")
    if not args.test_root:
        args.test_root = str(root / "OriginalTestData" / ds / "test")
    if not getattr(args, "proxy_real_root", None):
        args.proxy_real_root = args.test_root
    if not args.model_clean_path:
        candidates = [
            root / "OriginalTrainData" / ds / f"{args.model_name}.pth",
            root / "OriginalTrainData" / ds / "model_clean.pth",
        ]
        args.model_clean_path = str(next((p for p in candidates if p.is_file()), candidates[0]))
    if not args.image_size:
        mapping = {
            ("KMNIST", "LeNet5"): "(28, 28, 1)",
            ("KMNIST", "ResNet18"): "(32, 32, 1)",
            ("CIFAR10", "ResNet18"): "(32, 32, 3)",
            ("CIFAR10", "VGG"): "(32, 32, 3)",
            ("MNIST", "LeNet5"): "(28, 28, 1)",
            ("MNIST", "LeNet1"): "(28, 28, 1)",
            ("EMNIST", "LeNet5"): "(28, 28, 1)",
            ("EMNIST", "ResNet18"): "(32, 32, 1)",
        }
        args.image_size = mapping.get((ds, args.model_name), "(28, 28, 1)")
    if not args.output_dir:
        args.output_dir = str(
            PROJECT_ROOT / "phase1_outputs" / ds / args.noise_type / args.model_name /
            f"seed_{args.seed}" / f"{args.proxy_type}_n{args.proxy_per_class}"
        )
    if not args.model_cache_dir:
        args.model_cache_dir = str(Path(args.output_dir) / "model_cache")


def make_parser():
    p = argparse.ArgumentParser(description="ADDFL isolated Phase-1 runner")
    p.add_argument("--data_root", default=os.environ.get("ADDFL_DATA_ROOT", str(PROJECT_ROOT / "dataset")))
    p.add_argument("--dataset_name", required=True, choices=["MNIST", "KMNIST", "CIFAR10", "EMNIST"])
    p.add_argument("--noise_type", required=True,
                   choices=["RandomLabelNoise", "RandomDataNoise", "SpecificLabelNoise", "SpecificDataNoise", "RealLabelNoiseAggre"])
    p.add_argument("--model_name", required=True, choices=["LeNet1", "LeNet5", "ResNet18", "VGG"])
    p.add_argument("--class_path", default=None)
    p.add_argument("--model_args", default=None)
    p.add_argument("--model_clean_path", default=None)
    p.add_argument("--train_clean_root", default=None)
    p.add_argument("--train_noisy_root", default=None)
    p.add_argument("--test_root", default=None)
    p.add_argument("--proxy_real_root", default=None,
                   help="Independent clean image pool for real_flip proxies; defaults to test_root.")
    p.add_argument("--feature_root", default=None,
                   help="Optional folder-classified pool to extract features from; defaults to train_noisy_root.")
    p.add_argument("--image_size", default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--model_cache_dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--adv_epochs", type=int, default=1)
    p.add_argument("--adv_lr", type=float, default=0.001)
    p.add_argument("--attack_steps", type=int, default=7)
    p.add_argument("--pgd_epsilon", type=float, default=0.03)
    p.add_argument("--pgd_alpha", type=float, default=0.007)
    p.add_argument("--proxy_type", choices=["uniform", "gaussian", "real_flip", "proxy_free"], default="uniform")
    p.add_argument("--proxy_per_class", type=int, default=1)
    p.add_argument("--reuse_model_cache", action="store_true")
    p.add_argument("--allow_partial_checkpoint", action="store_true")
    return p


def main():
    args = make_parser().parse_args()
    default_paths(args)
    for key in ("class_path", "model_args", "model_clean_path", "train_clean_root", "train_noisy_root"):
        if not os.path.exists(getattr(args, key)):
            raise FileNotFoundError(f"Required {key} not found: {getattr(args, key)}")
    if args.proxy_per_class < 1:
        raise ValueError("proxy_per_class must be >= 1")
    if args.adv_epochs < 1 or args.attack_steps < 1:
        raise ValueError("adv_epochs and attack_steps must be >= 1")
    engine = AdversarialPhase1(args)
    engine.run()


if __name__ == "__main__":
    main()
