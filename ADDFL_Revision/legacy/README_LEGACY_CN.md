# 旧版代码快照说明

本目录保存本次对话中上传的 ADDFL 原始脚本快照，便于版本追溯和对照。

- `adversarial_original.py`：原始 ADDFL 实现；不作为最终返修实验入口。
- `run_all_original.py` / `eval_all_original.py`：原始批量执行与汇总脚本。
- `dataset_original.py` / `models_uploaded_reference.py` / `evaluation_original.py`：上传的原始数据、模型、评价实现快照。
- `*noise*_original.py`：原始噪声注入脚本。
- `train_resnet18_*_original.py`：原始训练脚本。
- `*_model_args_reference.pth`：本次对话上传的 KMNIST/CIFAR-10 模型参数配置快照。

不要直接在本目录运行旧 `run_all_original.py` 来生成返修最终结果。最终实验统一使用上层 `scripts/` 和 `src/`。
