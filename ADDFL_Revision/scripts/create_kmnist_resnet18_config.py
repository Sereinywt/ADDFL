#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
from src.common import load_config

src = Path("config/revision_config.json")
cfg = load_config(str(src))

root = Path(cfg["output_root"])
args_path = root / "configs" / "kmnist_resnet18_retrained_args.pth"

km = cfg["datasets"]["KMNIST"]
km["resnet_stem"] = "cifar"
km["input_size"] = [28, 28, 1]
km.setdefault("model_input_sizes", {})["LeNet5"] = [28, 28, 1]
km["model_input_sizes"]["ResNet18"] = [28, 28, 1]
km["eval_model_args"] = str(args_path)

# Keep the already verified LeNet5 normfix pair available in this dedicated config.
overrides = cfg.setdefault("checkpoint_overrides", {})
km_overrides = overrides.setdefault("KMNIST", {})
lenet = km_overrides.setdefault("LeNet5", {})
lenet["clean"] = (
    "/root/autodl-tmp/ywt/phase1_outputs_normfix/KMNIST/"
    "RandomLabelNoise/LeNet5/seed_42/uniform_n1/model_cache/model_clean.pth"
)
lenet.setdefault("RandomLabelNoise", {})["adv"] = (
    "/root/autodl-tmp/ywt/phase1_outputs_normfix/KMNIST/"
    "RandomLabelNoise/LeNet5/seed_42/uniform_n1/model_cache/model_adv.pth"
)

# The ResNet18 paths are registered by the training script only after passing
# the quality gate.
resnet = km_overrides.setdefault("ResNet18", {})
resnet["clean"] = str(
    root / "checkpoints" / "retrained_kmnist_resnet18" / "model_clean.pth"
)

cfg.setdefault("main_experiment", {})["adv_checkpoint_policy"] = "shared"

out = Path("config/revision_config_kmnist_resnet18_retrained.json")
out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print("Created:", out.resolve())
print("KMNIST ResNet18 stem:", km["resnet_stem"])
print("KMNIST ResNet18 input:", km["model_input_sizes"]["ResNet18"])
print("Eval args will be:", args_path)
print("LeNet5 normfix pair registered for RandomLabelNoise.")
