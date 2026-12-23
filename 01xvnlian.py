import os  # 详细注释：导入 os，用于处理文件系统和操作系统相关功能。
import time  # 详细注释：导入 time，用于记录训练开始和结束时间并计算耗时。
import random  # 详细注释：导入 random，用于随机抽样、随机打乱和训练时随机水平翻转。
from pathlib import Path  # 详细注释：从 pathlib 导入 Path，用面向对象方式拼接路径，兼容 Windows 中文路径。
from datetime import datetime  # 详细注释：导入 datetime，用当前时间生成训练结果文件夹名称。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
import numpy as np  # 详细注释：导入 numpy 并命名为 np，用于随机种子、数组处理和可视化网格计算。
import pandas as pd  # 详细注释：导入 pandas 并命名为 pd，用于读取、合并、筛选和保存 CSV 表格。
from PIL import Image, ImageDraw  # 详细注释：从 PIL 导入 Image，用于打开 CUB 鸟类图片并转换为 RGB 格式。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
import torch  # 详细注释：导入 PyTorch 主库，用于张量计算、模型训练、GPU 推理和权重保存。
from torch.utils.data import Dataset, DataLoader  # 详细注释：导入 Dataset 基类，用于自定义 CUB 鸟类目标检测数据集读取逻辑。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
import torchvision  # 详细注释：导入 torchvision，用于直接调用 Faster R-CNN 等计算机视觉模型。
from torchvision.transforms import functional as F  # 详细注释：导入 torchvision.transforms.functional 并命名为 F，用于图片转 Tensor 和水平翻转。
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor  # 详细注释：导入 FastRCNNPredictor，用于替换检测模型最后的分类和框回归输出层。
from torchvision.ops import box_iou  # 详细注释：导入 box_iou，用于计算预测框和真实框的交并比 IoU。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
import matplotlib.pyplot as plt  # 详细注释：导入 matplotlib.pyplot 并命名为 plt，用于绘制 loss 曲线和预测展示图。
from tqdm import tqdm  # 详细注释：导入 tqdm，用于在训练和验证循环中显示进度条。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 1. 基础配置
# =========================================================
PROJECT_ROOT = Path(os.environ.get("CUB200_PROJECT_ROOT", Path(__file__).resolve().parent))  # 详细注释：指定本项目代码和训练结果所在的主目录，后续所有输入输出路径都基于它拼接。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
METADATA_CSV = PROJECT_ROOT / "outputs" / "cub_20classes_metadata.csv"  # 详细注释：指定 00 数据检查脚本生成的元数据表，里面包含图片路径、类别、边界框和训练测试划分。
CLASS_MAP_CSV = PROJECT_ROOT / "outputs" / "class_map_20classes.csv"  # 详细注释：指定类别映射表，用来把原始 CUB 类别编号转换成当前实验使用的 20 类编号和类别名。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
RUNS_DIR = PROJECT_ROOT / "runs"  # 详细注释：指定训练结果总目录，每一次训练都会在该目录下创建一个独立运行文件夹。
RUNS_DIR.mkdir(parents=True, exist_ok=True)  # 详细注释：创建目标目录，并允许父目录不存在时一起创建，保证后续保存文件不会失败。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
RUN_NAME = "fasterrcnn_cub20_" + datetime.now().strftime("%Y%m%d_%H%M%S")  # 详细注释：用当前日期时间生成本次训练运行名称，避免不同训练结果互相覆盖。
SAVE_DIR = RUNS_DIR / RUN_NAME  # 详细注释：指定本次运行的实际保存目录，模型权重、日志、曲线和预测图都会写入这里。
SAVE_DIR.mkdir(parents=True, exist_ok=True)  # 详细注释：创建目标目录，并允许父目录不存在时一起创建，保证后续保存文件不会失败。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 第一次建议 True，只跑 1 个 epoch 和少量数据，确认流程没问题
# 确认没问题后，改成 False，再正式训练
DEBUG_FAST_RUN = False  # 详细注释：控制是否启用快速调试模式；True 时只跑少量样本检查流程，False 时进行正式训练。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 正式训练参数
NUM_EPOCHS = 10  # 详细注释：设置正式训练轮数，1 个 epoch 表示模型完整看一遍训练集。
BATCH_SIZE = 2  # 详细注释：设置每次送入模型的图片数量；Faster R-CNN 占显存较多，所以这里使用较小批量。
LR = 0.0025  # 详细注释：设置学习率 Learning Rate，决定每次根据损失更新模型参数时步子迈多大。
WEIGHT_DECAY = 0.0005  # 详细注释：设置权重衰减，用来限制参数过大，降低模型死记硬背训练集的过拟合风险。
MOMENTUM = 0.9  # 详细注释：设置 SGD 优化器的动量，让参数更新方向更平滑，减少训练过程中的剧烈抖动。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# RTX 4060 Laptop GPU 建议先用这个尺寸，稳定、省显存
IMAGE_MIN_SIZE = 512  # 详细注释：设置输入模型前图片短边缩放尺寸，在保留细节和控制显存之间折中。
IMAGE_MAX_SIZE = 768  # 详细注释：设置输入模型前图片长边最大尺寸，避免大图导致 GPU 显存占用过高。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# Windows + PyCharm 下建议先设为 0，最稳
NUM_WORKERS = 0  # 详细注释：设置 DataLoader 读取数据的子进程数量；Windows 环境设为 0 更稳定。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 使用混合精度，加快训练并减少显存占用
USE_AMP = True  # 详细注释：控制是否启用自动混合精度 AMP，在 CUDA 可用时可减少显存并加速训练。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 模型选择：resnet50 更适合写项目书；mobilenet 更快但学术感稍弱
MODEL_NAME = "resnet50"  # 可选："resnet50" 或 "mobilenet"  # 详细注释：指定使用的检测模型骨干网络，resnet50 更适合课程报告展示，mobilenet 更轻量。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 验证集可视化数量
VIS_NUM = 12  # 详细注释：设置每次保存预测展示图时抽取的验证图片数量。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 固定随机种子，保证结果可复现
SEED = 42  # 详细注释：设置随机种子，让随机抽样、随机翻转和训练过程尽量可复现。
random.seed(SEED)  # 详细注释：把随机种子写入对应库，尽量保证抽样、增强和训练过程可复现。
np.random.seed(SEED)  # 详细注释：把随机种子写入对应库，尽量保证抽样、增强和训练过程可复现。
torch.manual_seed(SEED)  # 详细注释：把随机种子写入对应库，尽量保证抽样、增强和训练过程可复现。
torch.cuda.manual_seed_all(SEED)  # 详细注释：把随机种子写入对应库，尽量保证抽样、增强和训练过程可复现。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 2. 数据集定义
# =========================================================
class CUBDetectionDataset(Dataset):  # 详细注释：定义 CUB 鸟类目标检测数据集类，让 PyTorch 知道如何读取图片、真实框和类别标签。
    def __init__(self, dataframe, train=True):  # 详细注释：初始化数据集对象，保存传入的元数据表和当前是否为训练模式。
        self.df = dataframe.reset_index(drop=True)  # 详细注释：保存重置索引后的样本表，确保按 idx 读取时索引连续。
        self.train = train  # 详细注释：记录当前数据集是否用于训练，训练模式下会启用随机数据增强。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    def __len__(self):  # 详细注释：返回数据集中样本总数，DataLoader 会用它判断一轮需要读取多少张图片。
        return len(self.df)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    def __getitem__(self, idx):  # 详细注释：按索引读取一张图片及其边界框、类别标签，并整理成 Faster R-CNN 需要的格式。
        row = self.df.iloc[idx]  # 详细注释：取出当前样本在 metadata 中对应的一行，包含图片路径、类别和边界框信息。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        img_path = Path(row["full_path"])  # 详细注释：把当前样本的图片路径转换成 Path 对象，便于安全打开图片。
        image = Image.open(img_path).convert("RGB")  # 详细注释：保存当前样本图片，后续会转换为 RGB 或 Tensor 送入模型。
        img_w, img_h = image.size  # 详细注释：保存当前图片宽度，用于裁剪边界框并处理水平翻转。；保存当前图片高度，用于裁剪边界框并防止坐标越界。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        x = float(row["x"])  # 详细注释：读取真实框左上角 x 坐标，这是 CUB 原始标注中的横向起点。
        y = float(row["y"])  # 详细注释：读取真实框左上角 y 坐标，这是 CUB 原始标注中的纵向起点。
        w = float(row["w"])  # 详细注释：读取真实框宽度，用于计算右下角 x2 坐标。
        h = float(row["h"])  # 详细注释：读取真实框高度，用于计算右下角 y2 坐标。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        x1 = max(0.0, x)  # 详细注释：保存真实框左上角 x 坐标，并限制不能小于图片左边界。
        y1 = max(0.0, y)  # 详细注释：保存真实框左上角 y 坐标，并限制不能小于图片上边界。
        x2 = min(float(img_w - 1), x + w)  # 详细注释：保存真实框右下角 x 坐标，并限制不能超过图片右边界。
        y2 = min(float(img_h - 1), y + h)  # 详细注释：保存真实框右下角 y 坐标，并限制不能超过图片下边界。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        # 防止极个别异常框
        if x2 <= x1:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            x2 = min(float(img_w - 1), x1 + 1)  # 详细注释：保存真实框右下角 x 坐标，并限制不能超过图片右边界。
        if y2 <= y1:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            y2 = min(float(img_h - 1), y1 + 1)  # 详细注释：保存真实框右下角 y 坐标，并限制不能超过图片下边界。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        boxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)  # 详细注释：把 Python 数值或列表转换成 PyTorch 张量，使模型能够参与训练或推理计算。
        labels = torch.tensor([int(row["new_class_id"])], dtype=torch.int64)  # 详细注释：把 Python 数值或列表转换成 PyTorch 张量，使模型能够参与训练或推理计算。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        image_id = torch.tensor([int(row["image_id"])])  # 详细注释：把 Python 数值或列表转换成 PyTorch 张量，使模型能够参与训练或推理计算。
        area = torch.tensor([(x2 - x1) * (y2 - y1)], dtype=torch.float32)  # 详细注释：把 Python 数值或列表转换成 PyTorch 张量，使模型能够参与训练或推理计算。
        iscrowd = torch.tensor([0], dtype=torch.int64)  # 详细注释：把 Python 数值或列表转换成 PyTorch 张量，使模型能够参与训练或推理计算。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        # 训练阶段做随机水平翻转
        if self.train and random.random() < 0.5:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            image = F.hflip(image)  # 详细注释：保存当前样本图片，后续会转换为 RGB 或 Tensor 送入模型。
            old_x1 = boxes[:, 0].clone()  # 详细注释：保存翻转前边界框左侧坐标，用于水平翻转后重新计算框位置。
            old_x2 = boxes[:, 2].clone()  # 详细注释：保存翻转前边界框右侧坐标，用于水平翻转后重新计算框位置。
            boxes[:, 0] = img_w - old_x2  # 详细注释：水平翻转图片后重新计算边界框左侧 x 坐标，保证框仍然套住翻转后的鸟。
            boxes[:, 2] = img_w - old_x1  # 详细注释：水平翻转图片后重新计算边界框右侧 x 坐标，保证训练标签和增强后的图片一致。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        image = F.to_tensor(image)  # 详细注释：保存当前样本图片，后续会转换为 RGB 或 Tensor 送入模型。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        target = {  # 详细注释：把边界框、类别、图片编号、面积等标注整理成 Faster R-CNN 训练所需字典。
            "boxes": boxes,  # 详细注释：在 target 字典中保存真实边界框，供 Faster R-CNN 计算定位损失。
            "labels": labels,  # 详细注释：在 target 字典中保存真实类别标签，供 Faster R-CNN 计算分类损失。
            "image_id": image_id,  # 详细注释：在 target 字典中保存图片编号，方便追踪当前样本来源。
            "area": area,  # 详细注释：在 target 字典中保存目标框面积，是 torchvision 检测任务常用字段。
            "iscrowd": iscrowd,  # 详细注释：在 target 字典中标记目标是否为拥挤群体，CUB 单鸟任务中设置为 0。
        }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        return image, target  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def collate_fn(batch):  # 详细注释：自定义批量拼接方式，避免不同尺寸图片被默认 DataLoader 强行堆叠而报错。
    return tuple(zip(*batch))  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 3. 构建 Faster R-CNN 模型
# =========================================================
def build_model(num_classes):  # 详细注释：构建 Faster R-CNN 检测模型，并把最后输出层改成适合当前鸟类类别数。
    print(f"正在构建模型：{MODEL_NAME}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if MODEL_NAME == "resnet50":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
                weights="DEFAULT",  # 详细注释：控制 torchvision 是否加载检测模型预训练权重；这里按训练脚本需求选择默认权重或空权重。
                min_size=IMAGE_MIN_SIZE,  # 详细注释：把模型输入图片短边约束到训练时使用的尺寸，保证训练和推理尺度一致。
                max_size=IMAGE_MAX_SIZE,  # 详细注释：限制模型输入图片长边，防止大图占用过多显存。
            )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
            print("已加载 Faster R-CNN ResNet50-FPN 预训练权重。")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        except Exception as e:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
            print("预训练权重加载失败，将使用随机初始化权重。")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
            print("错误信息：", e)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
                weights=None,  # 详细注释：控制 torchvision 是否加载检测模型预训练权重；这里按训练脚本需求选择默认权重或空权重。
                weights_backbone=None,  # 详细注释：控制骨干网络是否加载预训练权重，离线或复现实验时可设为 None。
                min_size=IMAGE_MIN_SIZE,  # 详细注释：把模型输入图片短边约束到训练时使用的尺寸，保证训练和推理尺度一致。
                max_size=IMAGE_MAX_SIZE,  # 详细注释：限制模型输入图片长边，防止大图占用过多显存。
            )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    elif MODEL_NAME == "mobilenet":  # 详细注释：当前一个条件不满足时继续判断该条件，选择对应的模型或路径处理方式。
        try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
            model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
                weights="DEFAULT",  # 详细注释：控制 torchvision 是否加载检测模型预训练权重；这里按训练脚本需求选择默认权重或空权重。
                min_size=IMAGE_MIN_SIZE,  # 详细注释：把模型输入图片短边约束到训练时使用的尺寸，保证训练和推理尺度一致。
                max_size=IMAGE_MAX_SIZE,  # 详细注释：限制模型输入图片长边，防止大图占用过多显存。
            )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
            print("已加载 Faster R-CNN MobileNetV3-FPN 预训练权重。")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        except Exception as e:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
            print("预训练权重加载失败，将使用随机初始化权重。")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
            print("错误信息：", e)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
            model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
                weights=None,  # 详细注释：控制 torchvision 是否加载检测模型预训练权重；这里按训练脚本需求选择默认权重或空权重。
                weights_backbone=None,  # 详细注释：控制骨干网络是否加载预训练权重，离线或复现实验时可设为 None。
                min_size=IMAGE_MIN_SIZE,  # 详细注释：把模型输入图片短边约束到训练时使用的尺寸，保证训练和推理尺度一致。
                max_size=IMAGE_MAX_SIZE,  # 详细注释：限制模型输入图片长边，防止大图占用过多显存。
            )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        raise ValueError("MODEL_NAME 只能是 resnet50 或 mobilenet")  # 详细注释：主动抛出参数或数据格式错误，说明当前输入不符合模型或脚本要求。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    # 替换分类头：20 个鸟类类别 + 1 个背景类
    in_features = model.roi_heads.box_predictor.cls_score.in_features  # 详细注释：读取原检测头输入特征维度，替换输出层时必须保持输入维度一致。
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)  # 详细注释：把 Faster R-CNN 原来的检测头替换成当前 20 类鸟加背景类的新输出头。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    return model  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 4. IoU 计算与验证指标
# =========================================================
@torch.no_grad()  # 详细注释：关闭梯度计算，验证和预测阶段不更新模型参数，从而减少显存占用并加快速度。
def evaluate_top1(model, data_loader, device, conf_thresh=0.05):  # 详细注释：在验证集上评估模型，统计定位准确率、分类准确率、综合检测准确率和漏检率。
    model.eval()  # 详细注释：切换到评估模式，关闭训练专用行为，保证验证或预测结果稳定。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    total = 0  # 详细注释：统计已经评估的验证或展示样本数量。
    loc_correct = 0  # 详细注释：统计预测框 IoU 达到 0.5 的样本数量，用于计算定位准确率。
    cls_correct = 0  # 详细注释：统计预测类别等于真实类别的样本数量，用于计算分类准确率。
    det_correct = 0  # 详细注释：统计位置和类别同时正确的样本数量，用于计算综合检测准确率。
    no_pred = 0  # 详细注释：统计模型没有输出任何预测框的样本数量，用于计算漏检率。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for images, targets in tqdm(data_loader, desc="Validating", leave=False):  # 详细注释：按 batch 遍历训练或验证数据，每次取出一组图片和对应真实标注。
        images = [img.to(device) for img in images]  # 详细注释：保存当前 batch 中的图片张量列表，会被移动到 GPU 或 CPU 上推理。
        outputs = model(images)  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        for output, target in zip(outputs, targets):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
            total += 1  # 详细注释：每处理一张验证图片就把总样本数加 1，后面计算准确率时作为分母。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            gt_box = target["boxes"][0].cpu()  # 详细注释：保存当前图片的真实边界框，用于和预测框计算 IoU。
            gt_label = int(target["labels"][0].cpu())  # 详细注释：保存真实类别显示文本或编号。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            if len(output["boxes"]) == 0:  # 详细注释：判断模型是否输出预测框，没有预测框时统计为漏检并跳过当前样本后续计算。
                no_pred += 1  # 详细注释：当模型没有输出预测框时把漏检计数加 1，用于计算 No Prediction Rate。
                continue  # 详细注释：跳过当前循环剩余步骤，继续处理下一个样本或下一个候选项。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            # 取置信度最高的一个预测框
            pred_box = output["boxes"][0].detach().cpu()  # 详细注释：保存模型置信度最高的预测框，用于绘图和 IoU 计算。
            pred_label = int(output["labels"][0].detach().cpu())  # 详细注释：保存预测类别显示文本或编号。
            pred_score = float(output["scores"][0].detach().cpu())  # 详细注释：保存模型对最高置信度预测框的置信度分数。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            iou = float(box_iou(pred_box.unsqueeze(0), gt_box.unsqueeze(0))[0, 0])  # 详细注释：保存预测框和真实框的交并比，衡量定位结果是否准确。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            if iou >= 0.5:  # 详细注释：根据 IoU 是否达到阈值判断预测框位置是否合格。
                loc_correct += 1  # 详细注释：当预测框 IoU 达到 0.5 时把定位正确数量加 1。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            if pred_label == gt_label:  # 详细注释：判断预测类别是否等于真实类别，用于统计分类正确数量。
                cls_correct += 1  # 详细注释：当预测类别等于真实类别时把分类正确数量加 1。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            if iou >= 0.5 and pred_label == gt_label and pred_score >= conf_thresh:  # 详细注释：根据 IoU 是否达到阈值判断预测框位置是否合格。
                det_correct += 1  # 详细注释：当预测位置和类别都正确时把综合检测正确数量加 1。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    metrics = {  # 详细注释：保存验证阶段计算出的定位准确率、分类准确率、综合检测准确率和漏检率。
        "total": total,  # 详细注释：记录验证或展示样本总数，用作准确率分母。
        "loc_acc_iou50": loc_correct / max(total, 1),  # 详细注释：记录 IoU 大于等于 0.5 的定位准确率。
        "cls_top1_acc": cls_correct / max(total, 1),  # 详细注释：记录预测第一类别等于真实类别的分类准确率。
        "det_acc_iou50_cls": det_correct / max(total, 1),  # 详细注释：记录位置和类别同时正确的综合检测准确率。
        "no_pred_rate": no_pred / max(total, 1),  # 详细注释：记录没有输出预测框的样本比例，用于衡量漏检情况。
    }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    return metrics  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 5. 可视化预测结果
# =========================================================
@torch.no_grad()  # 详细注释：关闭梯度计算，验证和预测阶段不更新模型参数，从而减少显存占用并加快速度。
def visualize_predictions(model, dataset, class_id_to_name, device, save_path, num_images=12):  # 详细注释：随机抽取验证图片，将真实框和预测框画到图片上并保存可视化结果。
    model.eval()  # 详细注释：切换到评估模式，关闭训练专用行为，保证验证或预测结果稳定。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    indices = list(range(len(dataset)))  # 详细注释：保存可视化时随机打乱后的样本索引列表。
    random.shuffle(indices)  # 详细注释：把验证样本索引随机打乱，保证可视化展示不是固定顺序的图片。
    indices = indices[:num_images]  # 详细注释：保存可视化时随机打乱后的样本索引列表。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    cols = 3  # 详细注释：设置可视化图片网格的列数。
    rows = int(np.ceil(num_images / cols))  # 详细注释：保存即将写入 CSV 的多行结果记录。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 5))  # 详细注释：保存 matplotlib 整体画布对象，用于统一保存多张预测图。；保存 matplotlib 子图坐标轴对象，用于逐张显示抽样图片。
    axes = np.array(axes).reshape(-1)  # 详细注释：保存 matplotlib 子图坐标轴对象，用于逐张显示抽样图片。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for ax_idx, data_idx in enumerate(indices):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        row = dataset.df.iloc[data_idx]  # 详细注释：取出当前样本在 metadata 中对应的一行，包含图片路径、类别和边界框信息。
        img_path = Path(row["full_path"])  # 详细注释：把当前样本的图片路径转换成 Path 对象，便于安全打开图片。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        pil_img = Image.open(img_path).convert("RGB")  # 详细注释：保存用于绘制的 PIL 图片副本，避免直接破坏原始图片文件。
        draw = ImageDraw.Draw(pil_img)  # 详细注释：创建 PIL 绘图对象，用于在图片上画红色真实框和绿色预测框。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        # GT 框
        gt_x1 = float(row["x"])  # 详细注释：保存 gt_x1 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        gt_y1 = float(row["y"])  # 详细注释：保存 gt_y1 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        gt_x2 = gt_x1 + float(row["w"])  # 详细注释：保存 gt_x2 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        gt_y2 = gt_y1 + float(row["h"])  # 详细注释：保存 gt_y2 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        gt_label = int(row["new_class_id"])  # 详细注释：保存真实类别显示文本或编号。
        gt_name = class_id_to_name.get(gt_label, str(gt_label))  # 详细注释：根据真实类别编号查到鸟类名称，用于可视化标题。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        draw.rectangle([gt_x1, gt_y1, gt_x2, gt_y2], outline=(255, 0, 0), width=3)  # 详细注释：在图片上绘制边界框，红色通常表示真实框，绿色通常表示模型预测框。
        draw.text((gt_x1, max(0, gt_y1 - 18)), f"GT: {gt_name}", fill=(255, 0, 0))  # 详细注释：在图片上写入类别、置信度或 IoU，方便肉眼理解预测结果。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        img_tensor = F.to_tensor(pil_img).to(device)  # 详细注释：保存 img_tensor 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        output = model([img_tensor])[0]  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        title = f"GT: {gt_name}"  # 详细注释：保存当前子图标题，展示真实类别、预测类别、置信度和 IoU。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        if len(output["boxes"]) > 0:  # 详细注释：判断模型是否输出预测框，没有预测框时统计为漏检并跳过当前样本后续计算。
            pred_box = output["boxes"][0].detach().cpu().numpy()  # 详细注释：保存模型置信度最高的预测框，用于绘图和 IoU 计算。
            pred_label = int(output["labels"][0].detach().cpu())  # 详细注释：保存预测类别显示文本或编号。
            pred_score = float(output["scores"][0].detach().cpu())  # 详细注释：保存模型对最高置信度预测框的置信度分数。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            pred_name = class_id_to_name.get(pred_label, str(pred_label))  # 详细注释：根据预测类别编号查到鸟类名称，用于可视化标题。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            px1, py1, px2, py2 = pred_box.tolist()  # 详细注释：保存 px1, py1, px2, py2 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            draw.rectangle([px1, py1, px2, py2], outline=(0, 255, 0), width=3)  # 详细注释：在图片上绘制边界框，红色通常表示真实框，绿色通常表示模型预测框。
            draw.text((px1, py2 + 4), f"Pred: {pred_name} {pred_score:.2f}", fill=(0, 128, 0))  # 详细注释：在图片上写入类别、置信度或 IoU，方便肉眼理解预测结果。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            iou = float(box_iou(  # 详细注释：保存预测框和真实框的交并比，衡量定位结果是否准确。
                torch.tensor([[px1, py1, px2, py2]], dtype=torch.float32),  # 详细注释：处理代码片段 'torch.tensor([[px1, py1, px2, py2]], dty'，这一片段是当前函数调用、数据结构或控制流程的一部分。
                torch.tensor([[gt_x1, gt_y1, gt_x2, gt_y2]], dtype=torch.float32),  # 详细注释：处理代码片段 'torch.tensor([[gt_x1, gt_y1, gt_x2, gt_y'，这一片段是当前函数调用、数据结构或控制流程的一部分。
            )[0, 0])  # 详细注释：处理代码片段 ')[0, 0])'，这一片段是当前函数调用、数据结构或控制流程的一部分。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            title = f"GT: {gt_name}\nPred: {pred_name} | Score: {pred_score:.2f} | IoU: {iou:.2f}"  # 详细注释：保存当前子图标题，展示真实类别、预测类别、置信度和 IoU。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        ax = axes[ax_idx]  # 详细注释：保存当前子图对象，用于显示一张图片及其标题。
        ax.imshow(pil_img)  # 详细注释：操作当前可视化子图，显示图片、标题或关闭多余坐标轴。
        ax.set_title(title, fontsize=9)  # 详细注释：操作当前可视化子图，显示图片、标题或关闭多余坐标轴。
        ax.axis("off")  # 详细注释：操作当前可视化子图，显示图片、标题或关闭多余坐标轴。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for i in range(len(indices), len(axes)):  # 详细注释：按指定次数循环，通常用于遍历子图位置、样本编号或多次尝试字体大小。
        axes[i].axis("off")  # 详细注释：操作当前可视化子图，显示图片、标题或关闭多余坐标轴。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    plt.tight_layout()  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.savefig(save_path, dpi=200)  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.close()  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 6. 绘制 loss 曲线
# =========================================================
def plot_loss_curve(log_df, save_path):  # 详细注释：根据训练日志绘制 loss 变化曲线，用于观察模型是否逐步收敛。
    plt.figure(figsize=(10, 6))  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.plot(log_df["epoch"], log_df["train_loss"], marker="o", label="train_loss")  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.xlabel("Epoch")  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.ylabel("Loss")  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.title("Faster R-CNN Training Loss")  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.grid(True)  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.legend()  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.tight_layout()  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.savefig(save_path, dpi=200)  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
    plt.close()  # 详细注释：调用 matplotlib 绘图接口，设置图像标题、坐标轴、布局或保存结果图。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 7. 主训练流程
# =========================================================
def main():  # 详细注释：组织整个脚本的主流程，从读取数据到训练模型、验证指标、保存结果。
    print("=" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("Faster R-CNN 细粒度鸟类检测训练开始")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("项目目录：", PROJECT_ROOT)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("输出目录：", SAVE_DIR)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("=" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if not METADATA_CSV.exists():  # 详细注释：检查关键路径或文件是否缺失，缺失时给出清晰提示，避免后续读取时报错难以定位。
        raise FileNotFoundError(f"找不到元数据文件：{METADATA_CSV}")  # 详细注释：主动抛出文件缺失错误，并说明缺少哪个关键文件，方便用户修复路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if not CLASS_MAP_CSV.exists():  # 详细注释：检查关键路径或文件是否缺失，缺失时给出清晰提示，避免后续读取时报错难以定位。
        raise FileNotFoundError(f"找不到类别映射文件：{CLASS_MAP_CSV}")  # 详细注释：主动抛出文件缺失错误，并说明缺少哪个关键文件，方便用户修复路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    df = pd.read_csv(METADATA_CSV)  # 详细注释：读取指定 CSV 或 CUB 原始 txt 标注文件为 DataFrame，后续根据字段完成合并、筛选和统计。
    class_map_df = pd.read_csv(CLASS_MAP_CSV)  # 详细注释：读取指定 CSV 或 CUB 原始 txt 标注文件为 DataFrame，后续根据字段完成合并、筛选和统计。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    num_bird_classes = int(df["new_class_id"].nunique())  # 详细注释：保存当前实验选择的鸟类类别数。
    num_classes = num_bird_classes + 1  # 背景类 + 鸟类类别  # 详细注释：把鸟类类别数加背景类传给检测头，使输出维度和当前任务类别一致。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    class_id_to_name = {}  # 详细注释：保存类别编号到鸟类名称的映射字典。
    for _, row in class_map_df.iterrows():  # 详细注释：逐行遍历 DataFrame，把表格中的类别、路径或预测结果整理成字典或输出文件。
        class_id_to_name[int(row["new_class_id"])] = str(row["class_name"])  # 详细注释：把类别编号和鸟类名称写入字典，后续画图时可把数字标签显示成可读类别名。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
    val_df = df[df["split"] == "test"].copy().reset_index(drop=True)  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if DEBUG_FAST_RUN:  # 详细注释：判断是否启用快速调试模式，调试模式只用少量样本验证代码流程。
        print("当前为 DEBUG_FAST_RUN=True：只跑少量数据检查流程。")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        train_df = train_df.sample(n=min(80, len(train_df)), random_state=SEED).reset_index(drop=True)  # 详细注释：从数据表中随机抽取指定数量样本，用于调试、可视化或最终预测展示。
        val_df = val_df.sample(n=min(40, len(val_df)), random_state=SEED).reset_index(drop=True)  # 详细注释：从数据表中随机抽取指定数量样本，用于调试、可视化或最终预测展示。
        epochs = 1  # 详细注释：保存训练轮数，优先从日志最大 epoch 推断。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        epochs = NUM_EPOCHS  # 详细注释：保存训练轮数，优先从日志最大 epoch 推断。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    print("\n数据集划分：")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("训练样本数：", len(train_df))  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("验证样本数：", len(val_df))  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("鸟类类别数：", num_bird_classes)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("模型输出类别数：", num_classes, "，其中 0 为背景类")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    train_dataset = CUBDetectionDataset(train_df, train=True)  # 详细注释：把训练集 DataFrame 封装成 PyTorch Dataset，支持按索引读取图片和标注。
    val_dataset = CUBDetectionDataset(val_df, train=False)  # 详细注释：把测试集 DataFrame 封装成 PyTorch Dataset，用于验证和可视化。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    train_loader = DataLoader(  # 详细注释：按 batch 读取训练集样本，提供给训练循环。
        train_dataset,  # 详细注释：把已经封装好的 Dataset 对象传给 DataLoader，让它按 batch 读取图片和标注。
        batch_size=BATCH_SIZE,  # 详细注释：设置 DataLoader 每次取出的图片数量，检测模型显存占用大所以通常设小。
        shuffle=True,  # 详细注释：控制 DataLoader 是否打乱样本顺序；训练集打乱有利于稳定训练，验证集通常不打乱。
        num_workers=NUM_WORKERS,  # 详细注释：控制 DataLoader 读取数据的子进程数，Windows 下设为 0 更稳。
        collate_fn=collate_fn,  # 详细注释：把自定义批处理函数传给 DataLoader，保证不同尺寸图片能组成检测任务 batch。
        pin_memory=True,  # 详细注释：保存 pin_memory 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    val_loader = DataLoader(  # 详细注释：按 batch 读取验证集样本，提供给评估函数。
        val_dataset,  # 详细注释：把已经封装好的 Dataset 对象传给 DataLoader，让它按 batch 读取图片和标注。
        batch_size=1,  # 详细注释：设置 DataLoader 每次取出的图片数量，检测模型显存占用大所以通常设小。
        shuffle=False,  # 详细注释：控制 DataLoader 是否打乱样本顺序；训练集打乱有利于稳定训练，验证集通常不打乱。
        num_workers=NUM_WORKERS,  # 详细注释：控制 DataLoader 读取数据的子进程数，Windows 下设为 0 更稳。
        collate_fn=collate_fn,  # 详细注释：把自定义批处理函数传给 DataLoader，保证不同尺寸图片能组成检测任务 batch。
        pin_memory=True,  # 详细注释：保存 pin_memory 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
    print("\n当前设备：", device)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    if torch.cuda.is_available():  # 详细注释：判断当前设备是否为 CUDA GPU，用来决定是否启用 GPU 专属加速逻辑。
        print("GPU：", torch.cuda.get_device_name(0))  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    model = build_model(num_classes=num_classes)  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
    model.to(device)  # 详细注释：把模型或图片张量移动到当前计算设备，确保 GPU/CPU 上的数据位置一致。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    params = [p for p in model.parameters() if p.requires_grad]  # 详细注释：筛选出 requires_grad=True 的可训练参数，优化器只会更新这些模型参数。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    optimizer = torch.optim.SGD(  # 详细注释：保存 SGD 优化器，负责根据 loss 的梯度更新模型参数。
        params,  # 详细注释：把上一行创建好的对象作为多行函数调用的参数传入，供优化器或调度器继续使用。
        lr=LR,  # 详细注释：把学习率传给优化器，决定每次参数更新的步长。
        momentum=MOMENTUM,  # 详细注释：把动量系数传给 SGD，使参数更新方向更平滑。
        weight_decay=WEIGHT_DECAY,  # 详细注释：把权重衰减系数传给优化器，用于降低过拟合风险。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    lr_scheduler = torch.optim.lr_scheduler.StepLR(  # 详细注释：保存学习率调度器，每隔若干轮降低学习率以便后期稳定收敛。
        optimizer,  # 详细注释：把上一行创建好的对象作为多行函数调用的参数传入，供优化器或调度器继续使用。
        step_size=5,  # 详细注释：设置学习率调度器每隔多少个 epoch 衰减一次学习率。
        gamma=0.1,  # 详细注释：设置学习率每次衰减时乘上的比例，0.1 表示下降为原来的十分之一。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))  # 详细注释：保存 AMP 梯度缩放器，在混合精度训练时防止梯度数值过小。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    log_rows = []  # 详细注释：保存每一轮训练日志记录，训练结束或每轮结束后会转换为 train_log.csv。
    metric_rows = []  # 详细注释：保存每一轮验证指标记录，训练结束或每轮结束后会转换为 val_metrics.csv。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    best_det_acc = -1.0  # 详细注释：记录目前验证集中最好的综合检测准确率，用来判断是否保存 best_model。
    best_model_path = SAVE_DIR / "best_model.pth"  # 详细注释：指定验证效果最好模型的保存路径。
    last_model_path = SAVE_DIR / "last_model.pth"  # 详细注释：指定最后一轮训练结束模型的保存路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    start_time = time.time()  # 详细注释：记录训练开始时间，用于计算整个训练过程耗时。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for epoch in range(1, epochs + 1):  # 详细注释：按训练轮次循环，每一轮让模型完整学习一遍训练集并做一次验证。
        model.train()  # 详细注释：切换到训练模式，让模型启用训练阶段需要的行为并准备更新参数。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        running_loss = 0.0  # 详细注释：累计当前 epoch 中所有 batch 的总损失。
        loss_classifier_sum = 0.0  # 详细注释：累计当前 epoch 的分类损失，用于观察类别学习效果。
        loss_box_reg_sum = 0.0  # 详细注释：累计当前 epoch 的边界框回归损失，用于观察定位框修正效果。
        loss_objectness_sum = 0.0  # 详细注释：累计当前 epoch 的目标存在性损失，用于观察 RPN 是否能找到候选目标。
        loss_rpn_box_reg_sum = 0.0  # 详细注释：累计当前 epoch 的 RPN 框回归损失，用于观察候选框定位效果。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")  # 详细注释：保存 tqdm 进度条对象，用于实时显示当前 epoch 的训练进度和 loss。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        for images, targets in pbar:  # 详细注释：按 batch 遍历训练或验证数据，每次取出一组图片和对应真实标注。
            images = [img.to(device) for img in images]  # 详细注释：保存当前 batch 中的图片张量列表，会被移动到 GPU 或 CPU 上推理。
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]  # 详细注释：保存当前 batch 中每张图片的真实标注字典，用于训练或验证比较。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            optimizer.zero_grad(set_to_none=True)  # 详细注释：清空上一批数据留下的梯度，避免不同 batch 的梯度相互累加。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            with torch.cuda.amp.autocast(enabled=(USE_AMP and device.type == "cuda")):  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
                loss_dict = model(images, targets)  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
                losses = sum(loss for loss in loss_dict.values())  # 详细注释：把 loss_dict 中所有损失相加，得到当前 batch 用于反向传播的总损失。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            scaler.scale(losses).backward()  # 详细注释：执行反向传播，计算每个可训练参数应该如何根据 loss 调整。
            scaler.step(optimizer)  # 详细注释：在混合精度训练中通过 scaler 调用优化器更新模型参数。
            scaler.update()  # 详细注释：更新 AMP 缩放因子，让混合精度训练保持数值稳定。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            loss_value = float(losses.detach().cpu())  # 详细注释：把当前 batch 总损失转成普通浮点数，用于日志记录和进度条显示。
            running_loss += loss_value  # 详细注释：把当前 batch 的总损失累加到 epoch 总损失中，后面用于计算平均训练损失。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            loss_classifier_sum += float(loss_dict["loss_classifier"].detach().cpu())  # 详细注释：累加当前 batch 的分类损失，后面用于计算本轮平均分类损失。
            loss_box_reg_sum += float(loss_dict["loss_box_reg"].detach().cpu())  # 详细注释：累加当前 batch 的边界框回归损失，后面用于分析定位框修正效果。
            loss_objectness_sum += float(loss_dict["loss_objectness"].detach().cpu())  # 详细注释：累加当前 batch 的目标存在性损失，后面用于分析 RPN 是否能区分目标和背景。
            loss_rpn_box_reg_sum += float(loss_dict["loss_rpn_box_reg"].detach().cpu())  # 详细注释：累加当前 batch 的 RPN 框回归损失，后面用于分析候选框定位效果。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            pbar.set_postfix(loss=f"{loss_value:.4f}")  # 详细注释：把当前 batch 的 loss 显示到 tqdm 进度条右侧，方便训练时实时观察损失变化。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        lr_scheduler.step()  # 详细注释：更新学习率调度器，让训练后期学习率按计划下降。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        avg_loss = running_loss / max(len(train_loader), 1)  # 详细注释：计算当前 epoch 的平均总损失。
        avg_loss_classifier = loss_classifier_sum / max(len(train_loader), 1)  # 详细注释：计算当前 epoch 的平均分类损失。
        avg_loss_box_reg = loss_box_reg_sum / max(len(train_loader), 1)  # 详细注释：计算当前 epoch 的平均边界框回归损失。
        avg_loss_objectness = loss_objectness_sum / max(len(train_loader), 1)  # 详细注释：计算当前 epoch 的平均目标存在性损失。
        avg_loss_rpn_box_reg = loss_rpn_box_reg_sum / max(len(train_loader), 1)  # 详细注释：计算当前 epoch 的平均 RPN 框回归损失。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        metrics = evaluate_top1(model, val_loader, device)  # 详细注释：保存验证阶段计算出的定位准确率、分类准确率、综合检测准确率和漏检率。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        log_row = {  # 详细注释：整理当前 epoch 的训练损失和学习率，准备写入 train_log.csv。
            "epoch": epoch,  # 详细注释：记录当前训练轮次，方便在日志中对应每一轮 loss 和验证指标。
            "train_loss": avg_loss,  # 详细注释：记录当前 epoch 的平均总训练损失，用于观察模型整体是否收敛。
            "loss_classifier": avg_loss_classifier,  # 详细注释：记录分类损失，反映模型把鸟分到正确类别的学习情况。
            "loss_box_reg": avg_loss_box_reg,  # 详细注释：记录边界框回归损失，反映预测框位置修正得是否准确。
            "loss_objectness": avg_loss_objectness,  # 详细注释：记录目标存在性损失，反映 RPN 判断候选区域是否有鸟的能力。
            "loss_rpn_box_reg": avg_loss_rpn_box_reg,  # 详细注释：记录 RPN 候选框回归损失，反映候选框定位修正情况。
            "lr": optimizer.param_groups[0]["lr"],  # 详细注释：记录当前学习率，便于分析 StepLR 调度后学习率变化。
        }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        metric_row = {  # 详细注释：整理当前 epoch 的验证指标，准备写入 val_metrics.csv。
            "epoch": epoch,  # 详细注释：记录当前训练轮次，方便在日志中对应每一轮 loss 和验证指标。
            **metrics,  # 详细注释：把 evaluate_top1 返回的所有验证指标展开写入 metric_row，避免逐个字段手动复制。
        }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        log_rows.append(log_row)  # 详细注释：把当前 epoch 的训练日志加入列表，后续统一保存为 train_log.csv。
        metric_rows.append(metric_row)  # 详细注释：把当前 epoch 的验证指标加入列表，后续统一保存为 val_metrics.csv。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        log_df = pd.DataFrame(log_rows)  # 详细注释：保存训练日志 DataFrame，用于写 CSV 和绘制 loss 曲线。
        metric_df = pd.DataFrame(metric_rows)  # 详细注释：保存每轮验证指标 DataFrame，用于写 val_metrics.csv。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        log_df.to_csv(SAVE_DIR / "train_log.csv", index=False, encoding="utf-8-sig")  # 详细注释：把 DataFrame 保存成 CSV 文件，并使用 utf-8-sig 方便 Excel 正常打开中文。
        metric_df.to_csv(SAVE_DIR / "val_metrics.csv", index=False, encoding="utf-8-sig")  # 详细注释：把 DataFrame 保存成 CSV 文件，并使用 utf-8-sig 方便 Excel 正常打开中文。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        plot_loss_curve(log_df, SAVE_DIR / "loss_curve.png")  # 详细注释：调用 loss 曲线绘制函数，把训练日志转成可放入报告的曲线图。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        print("\n" + "-" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"Epoch {epoch}/{epochs} 完成")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"Train Loss: {avg_loss:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"Loc Acc@IoU0.5: {metrics['loc_acc_iou50']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"Cls Top1 Acc: {metrics['cls_top1_acc']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"Det Acc@IoU0.5+Cls: {metrics['det_acc_iou50_cls']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"No Prediction Rate: {metrics['no_pred_rate']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print("-" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        # 保存最优模型
        if metrics["det_acc_iou50_cls"] > best_det_acc:  # 详细注释：根据 IoU 是否达到阈值判断预测框位置是否合格。
            best_det_acc = metrics["det_acc_iou50_cls"]  # 详细注释：记录目前验证集中最好的综合检测准确率，用来判断是否保存 best_model。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            torch.save(  # 详细注释：把模型权重、类别映射和训练配置保存到 pth 文件，供后续预测脚本直接加载。
                {  # 详细注释：开始构造字典对象，里面会保存模型权重、训练配置或日志字段。
                    "epoch": epoch,  # 详细注释：记录当前训练轮次，方便在日志中对应每一轮 loss 和验证指标。
                    "model_state_dict": model.state_dict(),  # 详细注释：在 checkpoint 中保存模型所有可学习参数，这是后续预测加载权重的核心内容。
                    "optimizer_state_dict": optimizer.state_dict(),  # 详细注释：在 checkpoint 中保存优化器状态，便于需要时恢复训练。
                    "num_classes": num_classes,  # 详细注释：在 checkpoint 中保存输出类别数，预测脚本据此重建相同检测头。
                    "class_id_to_name": class_id_to_name,  # 详细注释：在 checkpoint 中保存类别编号到鸟名的映射，便于预测可视化显示类别名。
                    "metrics": metrics,  # 详细注释：在 checkpoint 中保存当前最优模型对应的验证指标。
                    "model_name": MODEL_NAME,  # 详细注释：在 checkpoint 中保存模型名称，方便预测和汇总时确认 backbone。
                    "image_min_size": IMAGE_MIN_SIZE,  # 详细注释：在 checkpoint 中保存训练时输入短边尺寸，预测时保持一致。
                    "image_max_size": IMAGE_MAX_SIZE,  # 详细注释：在 checkpoint 中保存训练时输入长边尺寸，预测时保持一致。
                },  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
                best_model_path,  # 详细注释：把模型保存路径传给 torch.save，决定当前 checkpoint 写入哪个 pth 文件。
            )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            visualize_predictions(  # 详细注释：调用预测可视化函数，生成带真实框和预测框的展示图片。
                model=model,  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
                dataset=val_dataset,  # 详细注释：保存 dataset 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
                class_id_to_name=class_id_to_name,  # 详细注释：保存类别编号到鸟类名称的映射字典。
                device=device,  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
                save_path=SAVE_DIR / "best_predictions.jpg",  # 详细注释：保存当前输出文件的完整路径。
                num_images=VIS_NUM,  # 详细注释：保存 num_images 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
            print("已保存当前最优模型：", best_model_path)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
            print("已保存当前最优预测图：", SAVE_DIR / "best_predictions.jpg")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        torch.cuda.empty_cache()  # 详细注释：释放未使用的 CUDA 显存缓存，降低长时间训练时显存压力。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    # 保存最后一轮模型
    torch.save(  # 详细注释：把模型权重、类别映射和训练配置保存到 pth 文件，供后续预测脚本直接加载。
        {  # 详细注释：开始构造字典对象，里面会保存模型权重、训练配置或日志字段。
            "epoch": epochs,  # 详细注释：记录当前训练轮次，方便在日志中对应每一轮 loss 和验证指标。
            "model_state_dict": model.state_dict(),  # 详细注释：在 checkpoint 中保存模型所有可学习参数，这是后续预测加载权重的核心内容。
            "optimizer_state_dict": optimizer.state_dict(),  # 详细注释：在 checkpoint 中保存优化器状态，便于需要时恢复训练。
            "num_classes": num_classes,  # 详细注释：在 checkpoint 中保存输出类别数，预测脚本据此重建相同检测头。
            "class_id_to_name": class_id_to_name,  # 详细注释：在 checkpoint 中保存类别编号到鸟名的映射，便于预测可视化显示类别名。
            "model_name": MODEL_NAME,  # 详细注释：在 checkpoint 中保存模型名称，方便预测和汇总时确认 backbone。
            "image_min_size": IMAGE_MIN_SIZE,  # 详细注释：在 checkpoint 中保存训练时输入短边尺寸，预测时保持一致。
            "image_max_size": IMAGE_MAX_SIZE,  # 详细注释：在 checkpoint 中保存训练时输入长边尺寸，预测时保持一致。
        },  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
        last_model_path,  # 详细注释：把模型保存路径传给 torch.save，决定当前 checkpoint 写入哪个 pth 文件。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    visualize_predictions(  # 详细注释：调用预测可视化函数，生成带真实框和预测框的展示图片。
        model=model,  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
        dataset=val_dataset,  # 详细注释：保存 dataset 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        class_id_to_name=class_id_to_name,  # 详细注释：保存类别编号到鸟类名称的映射字典。
        device=device,  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
        save_path=SAVE_DIR / "final_predictions.jpg",  # 详细注释：保存当前输出文件的完整路径。
        num_images=VIS_NUM,  # 详细注释：保存 num_images 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    elapsed = time.time() - start_time  # 详细注释：计算训练总耗时，用于训练结束后输出。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    print("\n" + "=" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("训练完成")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("总耗时：%.2f 分钟" % (elapsed / 60))  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("最佳 Det Acc@IoU0.5+Cls：%.4f" % best_det_acc)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("输出目录：", SAVE_DIR)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("=" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
if __name__ == "__main__":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
    main()  # 详细注释：当脚本作为主程序运行时执行 main 函数，启动完整流程。
