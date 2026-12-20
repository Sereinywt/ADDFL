# ADDFL Phase-1 补充实验代码包（仅新增文件）

## 重要说明

本压缩包按你的要求重新整理：**只包含本次返修需要新增的代码、启动脚本和一个新增的 CIFAR-10 预处理配置**。

本包不包含，也不会覆盖你原来已经有的以下文件：

- `adversarial.py`
- `run_all.py`、`eval_all.py`
- `utils/models.py`、`utils/dataset.py`、`utils/evaluation.py`
- 原始噪声生成脚本
- 原始数据集、模型权重、JSON 缓存和已有实验结果

Phase-1 主程序是新增文件 `adversarial_phase1_rebuttal.py`，它调用你项目中已有的 `utils/models.py`，并在新程序内部提供仅用于图像分类实验的轻量文件夹数据集读取器。原始 ADDFL 程序不需要修改。

## 1. 压缩包目录

```text
ADDFL_Phase1_Addons/
├── adversarial_phase1_rebuttal.py       # 新增：独立 Phase-1 实验入口
├── configs/
│   └── cifar10_model_args_phase1.pth    # 新增：匹配 CIFAR-10 训练脚本的 Normalize 参数
├── scripts/
│   ├── build_diagnostic_pool.py         # 新增：构造干净困难样本/标签故障/输入故障池
│   ├── evaluate_hard_vs_fault.py        # 新增：困难样本与故障样本区分评估
│   ├── analyze_label_memorization.py    # 新增：错误标签记忆化诊断
│   ├── evaluate_fault_ranking.py        # 新增：PoBL、RAUC、APFD、AUC-ROC
│   ├── run_proxy_ablation.py            # 新增：代理数据消融批量运行
│   ├── summarize_proxy_ablation.py      # 新增：汇总代理消融 CSV
│   ├── check_phase1_outputs.py          # 新增：检查输出维度与模型独立性
│   └── check_installation.py            # 新增：环境/导入检查
├── run_phase1_smoke.sh                  # 新增：代码与依赖检查
├── run_phase1_kmnist.sh                 # 新增：KMNIST 基础实验
├── run_phase1_cifar10.sh                # 新增：CIFAR-10 基础实验
├── run_phase1_proxy_ablation_kmnist.sh  # 新增：KMNIST 代理消融
├── run_phase1_proxy_ablation_cifar10.sh # 新增：CIFAR-10 代理消融
├── run_phase1_diagnostic_kmnist.sh      # 新增：KMNIST 困难样本诊断
└── run_phase1_diagnostic_cifar10.sh     # 新增：CIFAR-10 困难样本诊断
```

## 2. 上传和解压

建议把 ZIP 上传到截图中的项目根目录 `/autodl-tmp/ywt/`，然后：

```bash
cd /autodl-tmp/ywt
unzip -n ADDFL_Phase1_Addons.zip
```

`-n` 表示不覆盖已存在的同名文件。解压后会新增一个 `ADDFL_Phase1_Addons/` 文件夹；不会把新文件散落到原工程，也不会替换原有代码。

如果你的实际项目根目录不是 `/autodl-tmp/ywt/`，请替换为实际路径。

## 3. 数据路径

默认数据根目录是：

```text
<项目根目录>/dataset
```

也可以通过 `DATA_ROOT` 指定。该目录应包含原工程已有的：

```text
dataset/
├── OriginalTrainData/
│   └── KMNIST/
│       ├── train/<class>/*.png
│       └── LeNet5.pth
├── OriginalTestData/
│   └── KMNIST/test/<class>/*.png
├── RandomLabelNoise/
│   └── KMNIST/train/<class>/*.png
│       └── name2isfault.json
├── kmnist_classes.json
└── kmnist_model_args.pth
```

CIFAR-10 对应已有的 `OriginalTrainData/CIFAR10`、`OriginalTestData/CIFAR10`、`RandomDataNoise/CIFAR10`、`cifar10_classes.json` 等目录/文件。

如果服务器仍使用原 `run_all.py` 中的路径，可这样设置：

```bash
DATA_ROOT=/NVNUYucw/ywt/dataset
```

若按截图目录组织，则通常可尝试：

```bash
DATA_ROOT=/autodl-tmp/ywt/dataset
```

运行前请先确认以下文件真实存在：

```bash
ls "$DATA_ROOT/OriginalTrainData/KMNIST/LeNet5.pth"
ls "$DATA_ROOT/kmnist_classes.json"
ls "$DATA_ROOT/kmnist_model_args.pth"
ls "$DATA_ROOT/RandomLabelNoise/KMNIST/train/name2isfault.json"
```

本包不包含这些已有文件；若服务器上的文件名不同，请在命令行显式传入相应路径。

## 4. 运行顺序

先进入新增文件夹：

```bash
cd /autodl-tmp/ywt/ADDFL_Phase1_Addons
```

### 4.1 先做环境检查（不训练）

```bash
DATA_ROOT=/autodl-tmp/ywt/dataset bash run_phase1_smoke.sh
```

### 4.2 KMNIST 基础实验（建议首先运行）

```bash
DATA_ROOT=/autodl-tmp/ywt/dataset SEED=42 bash run_phase1_kmnist.sh
```

主要修正和检查：

- Clean Model 与 Adv Model 独立，Adv 训练不修改 Clean 参数；
- 检查 Clean 参数和模型状态是否保持不变；
- PGD 在原始像素预算下处理 Normalize 输入边界；
- 代理样本特征由实际模型输出计算，不再用正态分布随机采样预测统计量；
- 输出和模型缓存全部位于新目录 `phase1_outputs/`。

### 4.3 KMNIST 代理数据消融

```bash
DATA_ROOT=/autodl-tmp/ywt/dataset SEED=42 bash run_phase1_proxy_ablation_kmnist.sh
```

包含 Uniform、Gaussian、Real-Flip 和 Proxy-Free；前三类代理分别测试每类 1、5、10 个代理样本。结果自动评估并汇总到：

```text
phase1_outputs/proxy_ablation/KMNIST/RandomLabelNoise/LeNet5/seed_42/
    proxy_ablation_summary.csv
```

`Proxy-Free` 是使用真实参考样本的 Isolation Forest 对照，不是把原 Logistic Regression 直接删掉正类后继续训练。

### 4.4 KMNIST 困难样本诊断

```bash
DATA_ROOT=/autodl-tmp/ywt/dataset SEED=42 bash run_phase1_diagnostic_kmnist.sh
```

诊断池从原始干净测试集构造：

- Clean-Easy：Clean Model 正确预测、损失较低；
- Clean-Hard：Clean Model 正确预测、损失较高；
- Clean-Misclassified：干净图像但被 Clean Model 误分类；
- Label-Fault：真实图像配错误文件夹标签；
- Input-Fault：真实图像叠加高斯像素噪声、保留原类别。

主要指标包括 Fault vs. Clean-Hard AUC、Fault Recall@10%、Fault Precision@10% 和各组分数分布。

### 4.5 CIFAR-10 关键验证

```bash
DATA_ROOT=/autodl-tmp/ywt/dataset SEED=42 bash run_phase1_cifar10.sh
DATA_ROOT=/autodl-tmp/ywt/dataset SEED=42 bash run_phase1_proxy_ablation_cifar10.sh
DATA_ROOT=/autodl-tmp/ywt/dataset SEED=42 bash run_phase1_diagnostic_cifar10.sh
```

CIFAR-10 配置文件是本包新增文件。它使用你上传的 `train_resnet18_cifar10.py` 中的 CIFAR-10 mean/std。若服务器中的 ResNet18 checkpoint 实际使用了不同预处理，必须改用与该 checkpoint 训练时完全一致的预处理配置，不能只凭数据集名称推断。

## 5. 标签记忆化分析（可选）

仅对标签噪声运行。基础 KMNIST 实验完成后：

```bash
python scripts/analyze_label_memorization.py \
  --run_dir ../phase1_outputs/KMNIST/RandomLabelNoise/LeNet5/seed_42/uniform_n1 \
  --train_clean_root "$DATA_ROOT/OriginalTrainData/KMNIST/train" \
  --name2isfault "$DATA_ROOT/RandomLabelNoise/KMNIST/train/name2isfault.json" \
  --class_path "$DATA_ROOT/kmnist_classes.json" \
  --confidence_threshold 0.8
```

该脚本用一个操作性指标描述 Adv Model 是否高置信度预测错误标签；论文中应称为 noisy-label fitting / memorization indicator，不应把单一阈值解释为对模型内部记忆机制的严格证明。

## 6. 随机种子和结果报告

- `seed=42` 先用于单次调试，确认模型参数、特征维度、路径映射和排序文件均正确。
- 正式论文统计建议再运行 `42–46`，报告均值和标准差。
- 不要把调试用单次 seed=42 直接写成最终统计结论。
- 每个实验的输出单独写入项目根目录的 `phase1_outputs/`，不会覆盖原来的 `dataset/`、`results/` 或旧 JSON。

## 7. 注意事项

1. 本包只新增文件，不修改原始 ADDFL 代码。
2. 本包依赖项目中已有的 `utils/models.py` 和已有 Clean checkpoint、数据目录、类别 JSON、KMNIST model_args；这些没有复制进压缩包。
3. 新主程序内含轻量图像文件夹读取类，不需要复制或改写原来的 `utils/dataset.py`。
4. CIFAR-10 新增预处理配置只适用于与上传训练脚本的 Normalize 设置一致的 checkpoint。
5. 先完成 KMNIST seed=42 基础实验，再做消融和诊断；确认无误后再跑 CIFAR-10 和多种子。
6. 如果服务器环境已有 PyTorch/CUDA，请不要为了本包盲目升级 torch/torchvision。
