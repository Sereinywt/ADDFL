#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADDFL Phase-1 isolated implementation.

This file is intentionally separate from the original adversarial.py.
It keeps the original ADDFL feature layout and ranking strategy while fixing
Clean/Adv model separation, PGD bounds for normalized inputs, synthetic proxy
feature construction, and cache/output isolation. This optimized version keeps
all algorithmic definitions and command-line arguments unchanged while reducing
per-batch synchronization and reporting four paper-level timing stages.
"""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import json
import math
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
from sklearn.metrics import roc_auc_score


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
        # Four non-overlapping wall-clock stages matching the paper workflow.
        # CUDA synchronization is performed only at these stage boundaries.
        self.stage_times = {
            "stage_1_adversarial_model_generation_s": 0.0,
            "stage_2_feature_extraction_s": 0.0,
            "stage_3_detector_training_s": 0.0,
            "stage_4_suspiciousness_ranking_s": 0.0,
        }
        self.run_flags = {
            "adv_model_source": "not_started",
            "adversarial_training_performed": False,
            "model_cache_reused": False,
        }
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

    def _sync_device(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _has_stochastic_transform(transform):
        """Return True if a torchvision-style transform contains random ops."""
        if transform is None:
            return False
        if transform.__class__.__name__.startswith("Random"):
            return True
        children = getattr(transform, "transforms", None)
        if children is not None:
            return any(AdversarialPhase1._has_stochastic_transform(t) for t in children)
        return False

    def _loader_kwargs(self, generator=None):
        """Common loader settings; persistent workers are used only for deterministic transforms."""
        workers = int(self.args.num_workers)
        kwargs = {
            "num_workers": workers,
            "pin_memory": (self.device.type == "cuda"),
        }
        if generator is not None:
            kwargs["generator"] = generator
        if workers > 0:
            kwargs["prefetch_factor"] = 2
            # Keeping workers alive is safe for deterministic preprocessing.
            # For random augmentation, retain the original worker lifecycle/RNG behavior.
            if not self._has_stochastic_transform(self.transform):
                kwargs["persistent_workers"] = True
        return kwargs

    def _build_model(self):
        name = self.args.model_name
        ds = self.args.dataset_name.upper()
        if name == "ResNet18":
            if ds in ("CIFAR10", "CIFAR100"):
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
        for key in ("optimizer", "scheduler", "transform", "loss_fn", "criterion", "augmentation"):
            raw.pop(key, None)
        kwargs = {k: v for k, v in raw.items() if k in valid}
        for key in ("num_classes", "n_classes", "out_dim", "num_outputs", "classes"):
            if key in valid:
                kwargs[key] = self.class_num
                break
        # Automatically match grayscale ResNet stem to the clean checkpoint.
        if name == "ResNet18" and ds in ("KMNIST", "EMNIST", "MNIST"):
            ckpt_path = getattr(self.args, "model_clean_path", None)

            if not ckpt_path or not os.path.isfile(ckpt_path):
                raise FileNotFoundError(
                    f"Cannot locate clean checkpoint: {ckpt_path}"
                )

            ckpt = safe_torch_load(ckpt_path, map_location="cpu")
            ckpt_state = self._extract_state_dict(ckpt)

            conv1_weight = ckpt_state.get("conv1.weight")

            if conv1_weight is None:
                raise RuntimeError(
                    "Cannot find conv1.weight in the clean checkpoint."
                )

            conv1_shape = tuple(conv1_weight.shape)
            kernel_size = conv1_shape[-2:]

            if kernel_size == (7, 7):
                selected_stem = "imagenet"
            elif kernel_size == (3, 3):
                selected_stem = "cifar"
            else:
                raise RuntimeError(
                    f"Unsupported checkpoint conv1 shape: {conv1_shape}"
                )

            if "stem" in valid:
                kwargs["stem"] = selected_stem

            print(
                f"[MODEL ARCH] checkpoint={ckpt_path} | "
                f"conv1={conv1_shape} | selected_stem={selected_stem}"
            )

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
        """Train a deep-copied adversarial model; never mutate the clean model."""
        model_adv = copy.deepcopy(clean_model).to(self.device)
        model_adv.train()
        optimizer = torch.optim.SGD(model_adv.parameters(), lr=self.args.adv_lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss(reduction="none")

        for epoch in range(self.args.adv_epochs):
            # Accumulate the reporting loss on-device and read it once per epoch.
            total_loss = torch.zeros((), dtype=torch.float64, device=self.device)
            seen = 0
            for images, labels, _ in data_loader:
                images = images.to(self.device, non_blocking=(self.device.type == "cuda"))
                labels = labels.to(self.device, non_blocking=(self.device.type == "cuda")).long()
                with torch.no_grad():
                    initial_logits = model_adv(images)
                    initial_losses = criterion(initial_logits, labels)
                    weights = torch.where(
                        initial_losses < 2.0,
                        torch.ones_like(initial_losses),
                        0.3 * torch.ones_like(initial_losses),
                    )
                adv_images = self.pgd_attack(
                    model_adv, images, labels,
                    epsilon=self.args.pgd_epsilon,
                    alpha=self.args.pgd_alpha,
                    iters=attack_steps,
                )
                logits_adv = model_adv(adv_images)
                loss = (criterion(logits_adv, labels) * weights).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss.add_(loss.detach().to(torch.float64) * labels.size(0))
                seen += int(labels.size(0))
            mean_loss = (total_loss / max(seen, 1)).item()
            print(f"[ADV] epoch {epoch + 1}/{self.args.adv_epochs} loss={mean_loss:.6f}")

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
            **self._loader_kwargs(),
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
            self.run_flags.update({
                "adv_model_source": "reused_cache",
                "adversarial_training_performed": False,
                "model_cache_reused": True,
            })
            print(f"[CACHE] Reused isolated Adv checkpoint: {adv_cache}")
        else:
            self.run_flags.update({
                "adv_model_source": "trained_in_current_run",
                "adversarial_training_performed": True,
                "model_cache_reused": False,
            })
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
                **self._loader_kwargs(generator=generator),
            )
            model_adv = self.adv_train(model_clean, noisy_loader, attack_steps=self.args.attack_steps)
            torch.save(model_adv.state_dict(), adv_cache)
        return model_adv

    def Feature_Summary(self):
        # --------------------------------------------------------------
        # Stage 1: clean model loading + adversarial model generation.
        # The caller synchronizes immediately before the complete pipeline.
        # --------------------------------------------------------------
        stage1_t0 = time.perf_counter()
        model_clean = self._load_clean_model()

        # Keep one state snapshot (parameters + buffers) to verify that the
        # clean model is not modified by adversarial-model training.
        clean_state_before = {
            key: value.detach().clone()
            for key, value in model_clean.state_dict().items()
        }
        model_adv = self._load_or_train_adv(model_clean)

        clean_state_after = model_clean.state_dict()
        adv_parameters = dict(model_adv.named_parameters())
        clean_named_parameters = dict(model_clean.named_parameters())
        if clean_named_parameters.keys() != adv_parameters.keys():
            raise RuntimeError("Clean and Adv models have different parameter names.")

        clean_parameter_change = torch.stack([
            (clean_named_parameters[name].detach().float() - clean_state_before[name].float())
            .abs().max()
            for name in clean_named_parameters
        ]).max()
        clean_state_change = torch.stack([
            (clean_state_after[name].detach().float() - clean_state_before[name].float())
            .abs().max()
            for name in clean_state_before
        ]).max()
        parameter_l2_sq = torch.stack([
            (clean_named_parameters[name].detach().float() - adv_parameters[name].detach().float())
            .pow(2).sum()
            for name in clean_named_parameters
        ]).sum()
        check_values = torch.stack([
            clean_parameter_change,
            clean_state_change,
            parameter_l2_sq.sqrt(),
        ]).detach().cpu().tolist()
        clean_change, clean_state_change_value, parameter_l2 = [float(x) for x in check_values]

        if clean_change > 1e-10 or clean_state_change_value > 1e-10:
            raise RuntimeError(
                "Clean model state was modified during Adv training: "
                f"parameter_change={clean_change}, state_change={clean_state_change_value}"
            )
        if parameter_l2 <= 1e-10:
            raise RuntimeError("Clean and Adv checkpoints are identical; refusing to continue.")

        self.model_clean = model_clean
        self.model_adv = model_adv
        self._sync_device()
        self.stage_times["stage_1_adversarial_model_generation_s"] = (
            time.perf_counter() - stage1_t0
        )

        # --------------------------------------------------------------
        # Stage 2: full feature extraction + reference selection + saving.
        # Stage 1 has already synchronized before this stage begins.
        # --------------------------------------------------------------
        stage2_t0 = time.perf_counter()
        feature_ds, feature_loader = self._load_feature_dataset()
        expected_dim = 3 * self.class_num + 11
        num_samples = len(feature_ds)
        feature_buffer = torch.empty(
            (num_samples, expected_dim), dtype=torch.float32, device=self.device
        )
        label_buffer = torch.empty(
            (num_samples,), dtype=torch.long, device=self.device
        )
        disagreement_count = torch.zeros((), dtype=torch.int64, device=self.device)
        probability_l2_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        all_paths = []
        offset = 0

        model_clean.eval()
        model_adv.eval()
        with torch.inference_mode():
            for images, labels, paths in feature_loader:
                images = images.to(self.device, non_blocking=(self.device.type == "cuda"))
                labels = labels.to(self.device, non_blocking=(self.device.type == "cuda")).long()
                feature, prob_clean, prob_adv = self._features_from_batch(
                    model_clean, model_adv, images, labels
                )
                batch_size = int(labels.size(0))
                end = offset + batch_size
                if feature.shape[1] != expected_dim:
                    raise RuntimeError(
                        f"Feature dimension mismatch: got {feature.shape[1]}, expected {expected_dim}."
                    )
                if end > num_samples:
                    raise RuntimeError("Feature loader yielded more samples than the dataset length.")
                feature_buffer[offset:end].copy_(feature)
                label_buffer[offset:end].copy_(labels)
                disagreement_count.add_(
                    (prob_clean.argmax(1) != prob_adv.argmax(1)).sum()
                )
                probability_l2_sum.add_(
                    torch.linalg.vector_norm(prob_clean - prob_adv, ord=2, dim=1)
                    .sum().to(torch.float64)
                )
                if isinstance(paths, (tuple, list)):
                    all_paths.extend([str(p).replace("\\", "/") for p in paths])
                else:
                    all_paths.extend([str(paths)])
                offset = end

        if offset != num_samples:
            raise RuntimeError(
                f"Feature loader yielded {offset} samples, but dataset contains {num_samples}."
            )

        # Transfer the complete feature/label buffers only once after inference.
        features = feature_buffer.cpu().numpy().astype(np.float32, copy=False)
        labels_np = label_buffer.cpu().numpy().astype(np.int64, copy=False)
        disagreement, prob_l2 = torch.stack([
            disagreement_count.to(torch.float64), probability_l2_sum
        ]).cpu().tolist()
        disagreement = int(disagreement)
        prob_l2 = float(prob_l2)
        total = int(offset)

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

        self._save_json("full_Feature.json", features.tolist())
        self._save_json("image_list.json", self.image_list)
        self._save_json("gt_list.json", self.gt_list)
        onehot = np.eye(self.class_num, dtype=np.float32)[labels_np]
        self._save_json("gt_one_hot_list.json", onehot.tolist())
        self._save_json("random_index.json", random_index)

        diagnostics = {
            "clean_parameter_change_max_abs": float(clean_change),
            "clean_state_change_max_abs": float(clean_state_change_value),
            "clean_adv_parameter_l2": float(parameter_l2),
            "prediction_disagreement_rate": float(disagreement / max(total, 1)),
            "mean_probability_l2": float(prob_l2 / max(total, 1)),
            "num_feature_samples": int(total),
            "feature_dimension": int(features.shape[1]),
            "num_classes": int(self.class_num),
            "feature_root": os.path.abspath(self.args.feature_root or self.args.train_noisy_root),
            "training_root": os.path.abspath(self.args.train_noisy_root),
            "adv_model_source": self.run_flags["adv_model_source"],
        }
        self._save_json("model_diagnostics.json", diagnostics)
        self._sync_device()
        self.stage_times["stage_2_feature_extraction_s"] = time.perf_counter() - stage2_t0

        print("[FEATURE] shape=", features.shape)
        print("[MODEL CHECK]", json.dumps(diagnostics, ensure_ascii=False, indent=2))
        return features, self.stage_times["stage_2_feature_extraction_s"]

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
                images = torch.stack([item[0] for item in batch]).to(
                    self.device, non_blocking=(self.device.type == "cuda")
                )
                # Deliberately assign a wrong pseudo-label to a real clean image.
                pseudo = torch.full(
                    (len(batch),), (cls + 1) % self.class_num,
                    dtype=torch.long, device=self.device
                )
                with torch.inference_mode():
                    feat, _, _ = self._features_from_batch(model, model_adv, images, pseudo)
                rows.append(feat)
            return torch.cat(rows, dim=0).cpu().numpy().astype(np.float32, copy=False)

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
            with torch.inference_mode():
                feat, _, _ = self._features_from_batch(model, model_adv, images, pseudo)
            rows.append(feat)
        return torch.cat(rows, dim=0).cpu().numpy().astype(np.float32, copy=False)

    def _load_posthoc_fault_map(self):
        """Load binary fault annotations only after ranking, for evaluation/export."""
        candidates = [
            Path(self.args.train_noisy_root) / "name2isfault.json",
            self.output_dir / "name2isfault.json",
        ]
        for path in candidates:
            if path.is_file():
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                return {str(k).replace("\\", "/"): int(v) for k, v in raw.items()}, str(path)
        return {}, None

    def _build_original_label_index(self):
        """Map original clean filenames to their original class for post-hoc review."""
        root = Path(self.args.train_clean_root)
        index = {}
        if not root.is_dir():
            return index
        for class_name in self.class_names:
            class_dir = root / class_name
            if not class_dir.is_dir():
                continue
            label_id = int(self.class_map[class_name])
            for path in class_dir.iterdir():
                if not path.is_file() or path.suffix.lower() not in FolderClassDataset.IMAGE_EXTENSIONS:
                    continue
                key = path.name
                value = (label_id, str(path.resolve()))
                if key not in index:
                    index[key] = [value]
                else:
                    index[key].append(value)
        return index

    def _export_top_ranked_samples(self, features, order, scores):
        """Export top-ranked records; GT annotations are never used for detector fitting."""
        n = len(order)
        top_n = max(1, int(math.ceil(n * float(self.args.top_ranked_fraction))))
        top_n = min(top_n, n)
        top_k = min(int(self.args.top_ranked_k), n)
        fault_map, fault_map_path = self._load_posthoc_fault_map()
        original_index = self._build_original_label_index()
        id_to_name = {int(v): str(k) for k, v in self.class_map.items()}
        c = self.class_num
        scalar = 3 * c

        def get_fault(relpath):
            norm = str(relpath).replace("\\", "/")
            if norm in fault_map:
                return int(fault_map[norm])
            return fault_map.get(Path(norm).name)

        def make_record(rank, idx):
            relpath = str(self.image_list[int(idx)]).replace("\\", "/")
            basename = Path(relpath).name
            observed = int(self.gt_list[int(idx)])
            matches = original_index.get(basename, [])
            original_label = matches[0][0] if len(matches) == 1 else None
            original_path = matches[0][1] if len(matches) == 1 else None
            row = features[int(idx)]
            p_clean = row[:c]
            p_adv = row[2*c:3*c]
            clean_pred = int(np.argmax(p_clean))
            adv_pred = int(np.argmax(p_adv))
            fault = get_fault(relpath)
            return {
                "rank": int(rank),
                "relative_path": relpath,
                "sample_path": str((Path(self.args.train_noisy_root) / relpath).resolve()),
                "original_clean_image_path": original_path,
                "suspiciousness_score": float(scores[int(idx)]),
                "is_fault": None if fault is None else int(fault),
                "observed_label": observed,
                "observed_label_name": id_to_name.get(observed),
                "original_label": original_label,
                "original_label_name": id_to_name.get(original_label) if original_label is not None else None,
                "original_label_candidates": [int(x[0]) for x in matches] if len(matches) > 1 else [],
                "is_label_mismatch": (bool(original_label != observed) if original_label is not None else None),
                "clean_prediction": clean_pred,
                "clean_prediction_name": id_to_name.get(clean_pred),
                "clean_confidence": float(np.max(p_clean)),
                "adv_prediction": adv_pred,
                "adv_prediction_name": id_to_name.get(adv_pred),
                "adv_confidence": float(np.max(p_adv)),
                "prediction_agreement": bool(row[scalar + 10] > 0.5),
                "probability_l2": float(row[scalar + 6]),
                "clean_loss": float(row[scalar + 0]),
                "adv_loss": float(row[scalar + 1]),
                "clean_entropy": float(row[scalar + 2]),
                "adv_entropy": float(row[scalar + 3]),
                "confidence_difference_adv_minus_clean": float(row[scalar + 9]),
            }

        top_records = [make_record(rank + 1, int(idx)) for rank, idx in enumerate(order[:top_n])]
        top_k_records = [make_record(rank + 1, int(idx)) for rank, idx in enumerate(order[:top_k])]

        def save_records(stem, records):
            self._save_json(stem + ".json", records)
            if records:
                with open(self.output_dir / (stem + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                    writer.writeheader()
                    writer.writerows(records)

        save_records("top_ranked_samples_top10pct", top_records)
        save_records(f"top_ranked_samples_top{top_k}", top_k_records)

        annotated = [r["is_fault"] for r in top_records if r["is_fault"] is not None]
        all_fault_values = [get_fault(p) for p in self.image_list]
        all_fault_values = [v for v in all_fault_values if v is not None]
        top_faults = sum(int(v) for v in annotated)
        total_faults = sum(int(v) for v in all_fault_values)
        summary = {
            "top_fraction": float(self.args.top_ranked_fraction),
            "num_samples": int(n),
            "num_top_samples": int(top_n),
            "num_top_samples_with_fault_annotation": int(len(annotated)),
            "faults_in_top_fraction": int(top_faults),
            "total_faults_in_pool": int(total_faults),
            "precision_at_top_fraction": (float(top_faults / len(annotated)) if annotated else None),
            "recall_at_top_fraction": (float(top_faults / total_faults) if total_faults else None),
            "fault_annotation_file": fault_map_path,
            "note": "Fault annotations and original labels are attached after ranking for analysis only; they are not used to train the detector.",
        }
        self._save_json("top_ranked_summary.json", summary)
        print("[TOP SAMPLES]", json.dumps(summary, ensure_ascii=False))

    def _evaluate_ranking_posthoc(self, order, scores):
        """Compute benchmark metrics from fault annotations after ranking is fixed."""
        fault_map, fault_map_path = self._load_posthoc_fault_map()
        y_values = []
        missing = []
        for relpath in self.image_list:
            norm = str(relpath).replace("\\", "/")
            value = fault_map.get(norm, fault_map.get(Path(norm).name))
            if value is None:
                missing.append(norm)
                y_values.append(-1)
            else:
                y_values.append(int(value))

        if missing:
            result = {
                "status": "skipped_missing_fault_annotations",
                "missing_annotation_count": int(len(missing)),
                "num_samples": int(len(self.image_list)),
                "fault_annotation_file": fault_map_path,
            }
            self._save_json("evaluation_metrics.json", result)
            print("[EVALUATION] skipped: missing fault annotations for", len(missing), "samples")
            return result

        y = np.asarray(y_values, dtype=np.int64)
        n = len(y)
        m = int(y.sum())
        if m <= 0 or m >= n:
            result = {
                "status": "skipped_invalid_fault_class_counts",
                "num_samples": int(n),
                "num_faults": int(m),
                "fault_annotation_file": fault_map_path,
            }
            self._save_json("evaluation_metrics.json", result)
            print("[EVALUATION] skipped: fault annotations do not contain both classes")
            return result

        ranked_y = y[np.asarray(order, dtype=np.int64)]
        top_n = max(1, int(math.ceil(0.10 * n)))
        top_faults = int(ranked_y[:top_n].sum())
        pobl10 = float(top_faults / m)
        precision10 = float(top_faults / top_n)

        ratios = np.arange(101, dtype=np.float64)
        observed_curve, ideal_curve = [], []
        ideal_y = np.sort(y)[::-1]
        for pct in range(101):
            k = int((pct / 100.0) * n)
            observed_curve.append(float(ranked_y[:k].sum() / m))
            ideal_curve.append(float(ideal_y[:k].sum() / m))
        denom = float(np.trapz(ideal_curve, ratios))
        rauc = float(np.trapz(observed_curve, ratios) / denom) if denom > 0 else None
        auc = float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)))
        fault_positions = np.flatnonzero(ranked_y == 1)
        apfd = float(1.0 - (fault_positions.sum() / (n * m)) + (1.0 / (2.0 * n)))

        result = {
            "status": "ok",
            "num_samples": int(n),
            "num_faults": int(m),
            "fault_ratio": float(m / n),
            "top_10_percent_count": int(top_n),
            "faults_in_top_10_percent": int(top_faults),
            "PoBL_at_10_percent": pobl10,
            "Precision_at_10_percent": precision10,
            "RAUC": rauc,
            "AUC_ROC": auc,
            "APFD": apfd,
            "fault_annotation_file": fault_map_path,
            "note": "Evaluation labels are used only after ranking; they are not used for detector fitting.",
        }
        self._save_json("evaluation_metrics.json", result)
        print("[EVALUATION]", json.dumps(result, ensure_ascii=False))
        return result

    def Iteration(self, features):
        iteration_t0 = time.perf_counter()
        features = np.asarray(features, dtype=np.float32)
        random_index = self._load_json("random_index.json")
        if len(random_index) != self.class_num:
            raise RuntimeError(
                f"Expected one clean reference sample per class ({self.class_num}), got {len(random_index)}."
            )
        reference = features[np.asarray(random_index, dtype=np.int64)]
        proxy_type = self.args.proxy_type

        # --------------------------------------------------------------
        # Stage 3: proxy construction + detector fitting.
        # --------------------------------------------------------------
        stage3_t0 = time.perf_counter()
        detector = None
        clf = None
        if proxy_type == "proxy_free":
            detector = IsolationForest(
                n_estimators=300,
                contamination="auto",
                random_state=self.args.seed,
                n_jobs=-1,
            )
            detector.fit(reference)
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
            print(
                f"[RANK] LogisticRegression: real references={len(reference)}, "
                f"proxy samples={len(proxy)}, proxy_type={proxy_type}"
            )
        self._sync_device()
        self.stage_times["stage_3_detector_training_s"] = time.perf_counter() - stage3_t0

        # --------------------------------------------------------------
        # Stage 4: score all samples + sort + export + post-hoc evaluation.
        # --------------------------------------------------------------
        stage4_t0 = time.perf_counter()
        if proxy_type == "proxy_free":
            scores = -detector.decision_function(features)
        else:
            scores = clf.predict_proba(features)[:, 1]

        order = np.argsort(-scores)
        sorted_paths = [self.image_list[int(i)] for i in order]
        sorted_scores = scores[order].astype(float).tolist()
        sorted_pairs = [[p, float(s)] for p, s in zip(sorted_paths, sorted_scores)]

        self._save_json("noManual_results_list.json", sorted_paths)
        self._save_json("noManual_sorted_score_list.json", sorted_pairs)
        self._save_json("ranking_scores.json", scores.astype(float).tolist())
        self._save_json("ranking_order.npy.json", order.astype(int).tolist())

        self._export_top_ranked_samples(features, order, scores)
        self._evaluate_ranking_posthoc(order, scores)
        self._sync_device()
        self.stage_times["stage_4_suspiciousness_ranking_s"] = time.perf_counter() - stage4_t0

        elapsed = time.perf_counter() - iteration_t0
        print(
            f"[RANK] completed in {elapsed:.2f}s; ranked {len(sorted_paths)} samples"
        )
        return sorted_paths, sorted_pairs

    def _load_json(self, filename):
        with open(self.output_dir / filename, "r", encoding="utf-8") as f:
            return json.load(f)

    def run(self):
        seed_everything(self.args.seed)
        self._sync_device()
        total_t0 = time.perf_counter()

        features, _ = self.Feature_Summary()
        _, sorted_pairs = self.Iteration(features)

        # Stage 4 synchronizes before returning, so all queued GPU work is complete.
        total_time = time.perf_counter() - total_t0
        time_info = {
            "stage_1_adversarial_model_generation_s": float(
                self.stage_times["stage_1_adversarial_model_generation_s"]
            ),
            "stage_2_feature_extraction_s": float(
                self.stage_times["stage_2_feature_extraction_s"]
            ),
            "stage_3_detector_training_s": float(
                self.stage_times["stage_3_detector_training_s"]
            ),
            "stage_4_suspiciousness_ranking_s": float(
                self.stage_times["stage_4_suspiciousness_ranking_s"]
            ),
            "total_s": float(total_time),
            "adv_model_source": self.run_flags["adv_model_source"],
            "adversarial_training_performed": bool(self.run_flags["adversarial_training_performed"]),
            "model_cache_reused": bool(self.run_flags["model_cache_reused"]),
            "proxy_type": str(self.args.proxy_type),
            "proxy_per_class": int(self.args.proxy_per_class),
            "num_samples_ranked": int(len(self.image_list)),
            "timing_note": (
                "The four stages are non-overlapping wall-clock intervals. "
                "Stage 1 includes clean-checkpoint loading and either adversarial-model cache loading "
                "or PGD-based adversarial example generation and adversarial fine-tuning. "
                "Stage 2 includes feature-dataset setup, full feature extraction, per-class reference "
                "selection, and feature-artifact writing. Stage 3 includes proxy-feature construction "
                "(except for proxy_free) and detector fitting. Stage 4 includes suspiciousness scoring, "
                "sorting, ranking/top-ranked artifact export, and post-hoc metric calculation. "
                "CUDA synchronization is performed at stage boundaries, not per batch. "
                "If an Adv cache is reused, Stage 1 records cache loading rather than adversarial training."
            ),
        }
        self._save_json("phase1_time.json", time_info)
        config = vars(self.args).copy()
        config["resolved_device"] = str(self.device)
        config["resolved_output_dir"] = str(self.output_dir)
        config["resolved_model_cache_dir"] = str(self.model_cache_dir)
        config["run_flags"] = self.run_flags
        self._save_json("run_config.json", config)

        print("\n[TIMING SUMMARY - FOUR STAGES]")
        print(f"  Stage 1 | Adversarial model generation : {time_info['stage_1_adversarial_model_generation_s']:10.3f} s")
        print(f"  Stage 2 | Feature extraction           : {time_info['stage_2_feature_extraction_s']:10.3f} s")
        print(f"  Stage 3 | Detector training            : {time_info['stage_3_detector_training_s']:10.3f} s")
        print(f"  Stage 4 | Suspiciousness ranking        : {time_info['stage_4_suspiciousness_ranking_s']:10.3f} s")
        print(f"  Total                                  : {time_info['total_s']:10.3f} s")
        print(f"  Adv model source                       : {self.run_flags['adv_model_source']}")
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
            ("CIFAR100", "ResNet18"): "(32, 32, 3)",
            ("CIFAR100", "VGG"): "(32, 32, 3)",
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
    p.add_argument("--dataset_name", required=True, choices=["MNIST", "KMNIST", "CIFAR10", "CIFAR100", "EMNIST"])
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
    p.add_argument("--top_ranked_fraction", type=float, default=0.10,
                   help="Fraction of highest-scored samples to export for post-hoc analysis.")
    p.add_argument("--top_ranked_k", type=int, default=100,
                   help="Also export the top-K ranked sample records.")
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
    if not (0.0 < args.top_ranked_fraction <= 1.0):
        raise ValueError("top_ranked_fraction must be in (0, 1].")
    if args.top_ranked_k < 1:
        raise ValueError("top_ranked_k must be >= 1")
    if args.adv_epochs < 1 or args.attack_steps < 1:
        raise ValueError("adv_epochs and attack_steps must be >= 1")
    engine = AdversarialPhase1(args)
    engine.run()


if __name__ == "__main__":
    main()
