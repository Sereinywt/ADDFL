#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create an isolated KMNIST model_args file with checkpoint-compatible normalization."""
import argparse
import os
import torch
from torchvision import transforms

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Original kmnist_model_args.pth")
    parser.add_argument("--output", required=True, help="New normalized config path")
    args = parser.parse_args()

    if not os.path.isfile(args.source):
        raise FileNotFoundError(args.source)

    try:
        config = torch.load(args.source, map_location="cpu", weights_only=False)
    except TypeError:
        config = torch.load(args.source, map_location="cpu")

    if not isinstance(config, dict):
        raise TypeError(f"Expected dict in {args.source}, got {type(config)}")

    # Keep optimizer/loss and all other original settings; change only preprocessing.
    config = dict(config)
    config["transform"] = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(config, args.output)

    # Reload to verify the saved transform.
    try:
        check = torch.load(args.output, map_location="cpu", weights_only=False)
    except TypeError:
        check = torch.load(args.output, map_location="cpu")

    print("[PASS] Created isolated normalized KMNIST config")
    print("[SOURCE]", args.source)
    print("[OUTPUT]", args.output)
    print("[TRANSFORM]", check["transform"])

if __name__ == "__main__":
    main()
