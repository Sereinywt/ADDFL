import os
import torch
from torch.utils.data import DataLoader

from adversarial_phase1_rebuttal import (
    make_parser,
    default_paths,
    AdversarialPhase1,
    dataset,
    build_data_s_from_folder,
    safe_torch_load,
)

DATA_ROOT = "/root/autodl-tmp/ywt/dataset"
OUT = (
    "/root/autodl-tmp/ywt/phase1_outputs/"
    "KMNIST/RandomLabelNoise/LeNet5/seed_42/uniform_n1"
)
CACHE = os.path.join(OUT, "model_cache")

args = make_parser().parse_args([
    "--data_root", DATA_ROOT,
    "--dataset_name", "KMNIST",
    "--noise_type", "RandomLabelNoise",
    "--model_name", "LeNet5",
    "--seed", "42",
    "--image_size", "(28, 28, 1)",
    "--output_dir", OUT,
    "--model_cache_dir", CACHE,
    "--batch_size", "256",
    "--num_workers", "4",
    "--device", "cuda:0",
    "--reuse_model_cache",
])

default_paths(args)
engine = AdversarialPhase1(args)

# Load the original clean model.
model_clean = engine._load_clean_model()

# Load the already trained Adv model. No retraining.
adv_path = os.path.join(CACHE, "model_adv.pth")
assert os.path.isfile(adv_path), adv_path

model_adv = engine._build_model()
state = safe_torch_load(
    adv_path, map_location=engine.device
)
model_adv.load_state_dict(
    engine._extract_state_dict(state), strict=True
)

model_clean.eval()
model_adv.eval()

def evaluate(root, split_name):
    data_s = build_data_s_from_folder(
        root, args.class_path
    )

    ds = dataset(
        root=root,
        classes_path=args.class_path,
        transform=engine.transform,
        image_size=engine.image_size,
        image_set="",
        data_s=data_s,
    )

    loader = DataLoader(
        ds,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    total = 0
    correct_clean = 0
    correct_adv = 0
    disagreement = 0
    probability_distance = 0.0

    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(engine.device)
            labels = labels.to(engine.device)

            logits_clean = model_clean(images)
            logits_adv = model_adv(images)

            prob_clean = torch.softmax(logits_clean, dim=1)
            prob_adv = torch.softmax(logits_adv, dim=1)

            pred_clean = logits_clean.argmax(dim=1)
            pred_adv = logits_adv.argmax(dim=1)

            n = labels.size(0)
            total += n

            correct_clean += (
                pred_clean == labels
            ).sum().item()

            correct_adv += (
                pred_adv == labels
            ).sum().item()

            disagreement += (
                pred_clean != pred_adv
            ).sum().item()

            probability_distance += torch.linalg.vector_norm(
                prob_clean - prob_adv,
                ord=2,
                dim=1
            ).sum().item()

    print(f"\n===== {split_name} =====")
    print(f"Samples: {total}")
    print(f"Clean Accuracy: {100*correct_clean/total:.4f}%")
    print(f"Adv Accuracy: {100*correct_adv/total:.4f}%")
    print(f"Prediction Disagreement: {disagreement/total:.6f}")
    print(f"Mean Probability L2: {probability_distance/total:.6f}")


evaluate(args.train_clean_root, "Original Clean Training Set")
evaluate(args.test_root, "Original Clean Test Set")

