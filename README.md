# CUB-200-2011 (Top-20 Classes) Bird Detection with Faster R-CNN (PyTorch)

基于 PyTorch / torchvision 的 **Faster R-CNN (ResNet50-FPN)** 细粒度鸟类目标检测与类别识别流水线（**CUB-200-2011 前 20 类子集实验，非完整 200 类**）。

> **合规与复现声明**：
> - 本仓库**不包含**原始 `CUB_200_2011` 鸟类数据集、30 张预测单图、任何含鸟类原图的拼图以及模型权重（`.pth`）。
> - 仅保留代码、脱敏统计表、纯数据 Matplotlib 曲线图与官方数据集引用；**本轮（P3-A）未重新执行训练**，下文指标来源于历史训练与评估日志 `final_results/tables/`。

## 1. 项目背景

针对细粒度目标检测任务，基于 [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) 按类别编号排序的**前 20 类子集**（共 1,115 张图：官方训练 600 / 测试 515），实现数据校验、元数据导出、Faster R-CNN 训练、Top-1 单框评估与结果汇总的完整 3 阶段流水线。

## 2. 技术栈

- **检测框架**：PyTorch、torchvision（默认 `fasterrcnn_resnet50_fpn(weights="DEFAULT")`，亦支持切换 `fasterrcnn_mobilenet_v3_large_fpn`）
- **数据与可视化**：NumPy、Pandas、Pillow、Matplotlib、tqdm
- **历史实验硬件**：NVIDIA GeForce RTX 4060 Laptop GPU（启用 AMP 混合精度）

## 3. 架构与流水线

```mermaid
flowchart LR
    A["data/CUB_200_2011
(用户自行下载官方数据)"] --> B["00xvnlianceshi.py
完整性校验 & 前20类筛选"]
    B --> C["outputs/
cub_20classes_metadata.csv
class_map_20classes.csv"]
    C --> D["01xvnlian.py
Faster R-CNN ResNet50-FPN
10 Epochs / AMP"]
    D --> E["runs/<timestamp>/
best_model.pth & 日志"]
    E --> F["02predict.py
测试抽样推理 & 结果汇总"]
    F --> G["final_results/tables/
统计表与纯数据曲线图"]
```

| 脚本 | 职责说明 |
| :--- | :--- |
| `00xvnlianceshi.py` | 校验 CUB-200-2011 必备文件，解析 `train_test_split.txt` 与边界框，选取前 20 类导出元数据 CSV |
| `01xvnlian.py` | 构建 Faster R-CNN（21 类含背景 0），`batch_size=2`, `lr=0.0025`, `min_size=512`, `max_size=768`, `epochs=10`, `AMP=True`，按 Top-1 检测准确率保存 `best_model.pth` |
| `02predict.py` | 最终主推理与汇总脚本：加载 `best_model.pth`，对 30 张测试样本推理统计并导出汇总表 |

> **工程化变更**：已移除历史脚本 `02xvnlianhuizong.py`（经核实无其他脚本引用）；所有硬编码本地路径已替换为相对路径并支持环境变量 `CUB200_PROJECT_ROOT`、`CUB200_DATA_ROOT`、`CUB200_OUTPUT_DIR`。

## 4. 个人贡献说明

- **独立完成确认**：本项目经本人确认**由本人独立完成**（无需联合作者署名或授权），完成数据检查、模型训练、评估汇总脚本搭建与实验分析。
- 代码中的逐行详细中文注释与部分工具函数经过 AI 编程辅助整理。

## 5. 安装与运行方式

```bash
python -m pip install -r requirements.txt
# 请按本机 CUDA 版本参考 pytorch.org 安装匹配的 torch 与 torchvision
```

下载并解压 [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) 至 `data/CUB_200_2011/`（或通过 `CUB200_DATA_ROOT` 指定路径），依次执行：

```bash
python 00xvnlianceshi.py
python 01xvnlian.py
python 02predict.py
```

## 6. 实验指标（前 20 类子集，10 Epochs）

> **重要指标口径声明**：以下数据取自 `final_results/tables/`（历史实验日志，非本轮重训），均为**单图 Top-1 预测框准确率，并非标准 COCO `mAP@0.5` / `mAP@0.5:0.95`**。

- **数据规模**：20 类 / 1,115 张（训练 600，测试 515）
- **训练损失**：Epoch 1 `0.3598` → Epoch 10 **`0.1103`**
- **全量测试集（n = 515）Top-1 单框指标**：
  - 最佳定位准确率 `Loc Acc@IoU0.5`：**`98.45%`**（Epoch 7；Epoch 10 为 `98.06%`）
  - 分类 Top-1 准确率 `Cls Top1 Acc`：**`44.08%`**（Epoch 9–10）
  - 联合检测准确率 `Det Acc@IoU0.5+Cls`：**`43.88%`**（Epoch 9–10）
  - 无预测率 `no_prediction_rate`：`0.00%`（Epoch 6–10）
- **30 张随机展示样本（`seed=42`，`single_prediction_summary.csv` 重算）**：正确检出 `10/30`（**`33.33%`**），平均 IoU **`0.8153`**，平均置信度 **`0.3653`**。

### 纯数据统计图表

![Training Loss Curve](final_results/paper_figures/figure_02_loss_curve.png)
![Validation Top-1 Accuracy Curve](final_results/paper_figures/figure_03_validation_metrics.png)

## 7. 项目局限

- **子集实验**：仅训练 CUB-200-2011 前 20 类（非完整 200 类），且仅训练 10 epochs，类间细粒度差异大导致分类准确率（`44.08%`）显著落后定位准确率（`98.45%`）。
- **评估口径局限**：未计算标准 COCO `mAP@0.5` / `mAP@0.5:0.95` 或 AP per class。
- **验证/测试划分局限**：训练过程中直接将官方 `test` 划分（515 张）用作 `val_loader` 挑选 `best_model.pth`，存在一定乐观偏差。
- **未重跑与无权重**：仓库不含 `best_model.pth`，路径参数化后仅执行了静态语法检查（`py_compile`），尚未在完整数据上重训验证。

## 8. 第三方代码、数据来源与授权状态

- **框架与预训练权重**：PyTorch、torchvision 官方 `fasterrcnn_resnet50_fpn(weights="DEFAULT")`（不含第三方源码与权重）。
- **数据集官方引用**：Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset*. Computation & Neural Systems Technical Report, CNS-TR-2011-001. 官方地址：<https://www.vision.caltech.edu/datasets/cub_200_2011/>（本仓库**不包含**任何原始或派生鸟类图像）。
- **许可证状态**：待本人最终确认授权方式后补充 `LICENSE` 文件。

## English Summary

- **Overview**: A PyTorch Faster R-CNN training, validation, and single-image prediction pipeline trained on a **20-class subset of CUB-200-2011** (not the full 200-class dataset).
- **Reported Subset Metrics** (from clean historical logs, **not standard COCO mAP**):
  - Best localization accuracy: `98.45%`
  - Classification Top-1 accuracy: `44.08%`
  - Joint detection accuracy: `43.88%`
- **Transparency & Limitations**: Raw CUB-200-2011 images, trained checkpoints, and bird-photo collages are excluded. The official test split doubles as the validation split in the historical experiment, which is disclosed as an evaluation limitation.
- **Future Work**: Add standard `torchmetrics` / `pycocotools` mAP evaluation, introduce a separate validation split, and extend experiments toward the full 200 classes.
