# ADDFL KMNIST Normalization Fix (add-on only)

This patch contains only two new files. It does not include or replace the original ADDFL code, the existing Phase-1 implementation, datasets, or model checkpoints.

## Why this patch is needed

The checkpoint diagnosis showed that the existing KMNIST LeNet5 checkpoint obtains 91.25% test accuracy with:
- Grayscale(1)
- ToTensor()
- Normalize((0.5,), (0.5,))

but only 10.91% with the transform stored in the original `kmnist_model_args.pth`, which omits Normalize.

The patch creates a separate model_args file and runs the existing Phase-1 add-on with that config. It preserves the original model_args and checkpoint. After training, it evaluates Clean and Adv on the clean training/test sets with the same normalized transform and writes `model_quality_normalized.json`.

## Install

Unzip this package into the existing `ADDFL_Phase1_Addons` directory, merging the new files:
- `run_phase1_kmnist_normfix.sh`
- `scripts/create_kmnist_normalized_args.py`
- `scripts/evaluate_kmnist_models_normalized.py`

The existing `adversarial_phase1_rebuttal.py` and `scripts/` directory must remain in place.

## Run

From the existing `ADDFL_Phase1_Addons` directory:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

DATA_ROOT=/root/autodl-tmp/ywt/dataset \
SEED=42 \
ADV_EPOCHS=1 \
bash run_phase1_kmnist_normfix.sh
```

The run writes to `../phase1_outputs_normfix/`, not to the previous `phase1_outputs/` directory. It creates a separate normalized config and a fresh model cache. Do not pass `--reuse_model_cache`.

`ADV_EPOCHS=1` is a first corrected-pipeline validation run, not a final multi-seed result. Check the Clean/Adv test accuracies and model-difference diagnostics before launching the remaining experiments.
