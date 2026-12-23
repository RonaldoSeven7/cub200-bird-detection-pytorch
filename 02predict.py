from __future__ import annotations  # 详细注释：从指定模块导入本脚本需要的类、函数或类型注解，供后续数据处理和模型训练使用。
import os
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
import random  # 详细注释：导入 random，用于随机抽样、随机打乱和训练时随机水平翻转。
import shutil  # 详细注释：导入 shutil，用于复制结果图片到最终展示目录。
import sys  # 详细注释：导入 sys，用于把 main 函数返回值作为脚本退出状态码。
import traceback  # 详细注释：导入 traceback，用于在脚本报错时打印完整错误堆栈，方便定位问题。
from pathlib import Path  # 详细注释：从 pathlib 导入 Path，用面向对象方式拼接路径，兼容 Windows 中文路径。
from typing import Dict, Iterable, List, Optional, Tuple  # 详细注释：从指定模块导入本脚本需要的类、函数或类型注解，供后续数据处理和模型训练使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
import pandas as pd  # 详细注释：导入 pandas 并命名为 pd，用于读取、合并、筛选和保存 CSV 表格。
import torch  # 详细注释：导入 PyTorch 主库，用于张量计算、模型训练、GPU 推理和权重保存。
import torchvision  # 详细注释：导入 torchvision，用于直接调用 Faster R-CNN 等计算机视觉模型。
from PIL import Image, ImageDraw, ImageFont  # 详细注释：从 PIL 导入 Image，用于打开 CUB 鸟类图片并转换为 RGB 格式。
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor  # 详细注释：导入 FastRCNNPredictor，用于替换检测模型最后的分类和框回归输出层。
from torchvision.ops import box_iou  # 详细注释：导入 box_iou，用于计算预测框和真实框的交并比 IoU。
from torchvision.transforms import functional as F  # 详细注释：导入 torchvision.transforms.functional 并命名为 F，用于图片转 Tensor 和水平翻转。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# =========================================================
# 基础配置：只做推理和结果整理，不重新训练模型
# =========================================================
DEFAULT_PROJECT_ROOT = Path(os.environ.get("CUB200_PROJECT_ROOT", Path(__file__).resolve().parent))  # 详细注释：指定课程项目根目录，最终预测脚本会优先在该目录寻找模型、数据和结果文件。
DEFAULT_DATASET_ROOT = Path(os.environ.get("CUB200_DATA_ROOT", DEFAULT_PROJECT_ROOT / "data" / "CUB_200_2011"))  # 详细注释：指定默认 CUB 数据集目录，用于在 metadata 中路径失效时重新拼接图片路径。
DEFAULT_OUTPUTS_DIR = DEFAULT_PROJECT_ROOT / "outputs"  # 详细注释：指定默认 outputs 目录，里面保存数据检查生成的 metadata 和类别映射表。
DEFAULT_RUN_DIR = (  # 详细注释：指定默认训练结果目录，里面应包含 best_model.pth、训练日志和预测展示图。
    DEFAULT_PROJECT_ROOT  # 详细注释：这是默认训练结果路径的多行拼接部分，用来定位固定时间戳的 runs 目录。
    / "."  # 详细注释：这是默认训练结果路径的多行拼接部分，用来定位固定时间戳的 runs 目录。
    / "runs"  # 详细注释：这是默认训练结果路径的多行拼接部分，用来定位固定时间戳的 runs 目录。
    / "fasterrcnn_cub20_20260603_221307"  # 详细注释：这是默认训练结果路径的多行拼接部分，用来定位固定时间戳的 runs 目录。
)  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
MODEL_FILE_NAME = "best_model.pth"  # 详细注释：保存模型权重文件名，预测阶段会自动搜索该文件并加载最优模型。
METADATA_FILE_NAME = "cub_20classes_metadata.csv"  # 详细注释：保存元数据 CSV 文件名，预测阶段依赖它获取测试图片、真实框和真实类别。
CLASS_MAP_FILE_NAME = "class_map_20classes.csv"  # 详细注释：保存类别映射 CSV 文件名，预测阶段依赖它把类别编号转成鸟类名称。
SAMPLE_NUM = 30  # 详细注释：设置最终展示预测时随机抽取的测试图片数量。
SEED = 42  # 详细注释：设置随机种子，让随机抽样、随机翻转和训练过程尽量可复现。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def print_header(title: str) -> None:  # 详细注释：打印分隔标题，让预测脚本在控制台中的执行阶段更容易阅读。
    print("\n" + "=" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(title)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print("=" * 80)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def read_csv_robust(path: Path) -> pd.DataFrame:  # 详细注释：按多种编码尝试读取 CSV，避免 Windows 中文环境下因编码不同导致读取失败。
    """按 utf-8-sig、utf-8、gbk 顺序读取 CSV，兼容 Windows 中文路径。"""  # 详细注释：这是函数文档字符串，直接说明该函数的用途和兼容性处理方式。
    errors: List[str] = []  # 详细注释：定义带类型标注的变量 errors，让代码更清楚地表达它保存的数据类型和用途。
    for encoding in ("utf-8-sig", "utf-8", "gbk"):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
            return pd.read_csv(path, encoding=encoding)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
        except UnicodeDecodeError as exc:  # 详细注释：捕获 CSV 编码不匹配错误，继续尝试下一种编码读取文件。
            errors.append(f"{encoding}: {exc}")  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
    raise UnicodeDecodeError(  # 详细注释：主动抛出异常，把无法继续运行的原因明确暴露出来。
        "unknown",  # 详细注释：这是构造 UnicodeDecodeError 时需要的底层参数，用于给出 CSV 编码读取失败的异常信息。
        b"",  # 详细注释：这是构造 UnicodeDecodeError 时需要的底层参数，用于给出 CSV 编码读取失败的异常信息。
        0,  # 详细注释：这是构造 UnicodeDecodeError 时需要的底层参数，用于给出 CSV 编码读取失败的异常信息。
        1,  # 详细注释：这是构造 UnicodeDecodeError 时需要的底层参数，用于给出 CSV 编码读取失败的异常信息。
        f"无法读取 CSV 编码：{path}；已尝试 utf-8-sig、utf-8、gbk。{errors}",  # 详细注释：这是 CSV 编码读取失败时的中文错误信息，会列出已经尝试过的编码。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def safe_rglob(start: Path, file_name: str) -> Iterable[Path]:  # 详细注释：安全递归搜索文件，遇到无权限目录时跳过而不是让脚本直接崩溃。
    try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
        yield from start.rglob(file_name)  # 详细注释：把 rglob 找到的文件路径逐个交给调用方，用于自动搜索关键文件。
    except (OSError, PermissionError) as exc:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
        print(f"搜索目录时跳过不可访问路径：{start}，原因：{exc}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def candidate_search_roots() -> List[Path]:  # 详细注释：给出多个候选搜索根目录，用于在默认路径不一致时自动寻找关键文件。
    script_dir = Path(__file__).resolve().parent  # 详细注释：把字符串路径转换为 Path 对象，方便后续拼接路径、判断存在和读写文件。
    roots = [  # 详细注释：保存 roots 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        DEFAULT_PROJECT_ROOT,  # 详细注释：这是默认训练结果路径的多行拼接部分，用来定位固定时间戳的 runs 目录。
        script_dir,  # 详细注释：把该路径加入候选搜索目录列表，默认路径不一致时脚本会在这些位置查找关键文件。
        Path.cwd(),  # 详细注释：把该路径加入候选搜索目录列表，默认路径不一致时脚本会在这些位置查找关键文件。
        script_dir.parent,  # 详细注释：把该路径加入候选搜索目录列表，默认路径不一致时脚本会在这些位置查找关键文件。
        DEFAULT_PROJECT_ROOT.parent,  # 详细注释：这是默认训练结果路径的多行拼接部分，用来定位固定时间戳的 runs 目录。
        DEFAULT_PROJECT_ROOT,  # 详细注释：把该路径加入候选搜索目录列表，默认路径不一致时脚本会在这些位置查找关键文件。
        Path.cwd(),  # 详细注释：把该路径加入候选搜索目录列表，默认路径不一致时脚本会在这些位置查找关键文件。
    ]  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    unique_roots: List[Path] = []  # 详细注释：定义带类型标注的变量 unique_roots，让代码更清楚地表达它保存的数据类型和用途。
    seen = set()  # 详细注释：保存 seen 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
    for root in roots:  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
            resolved = root.resolve()  # 详细注释：保存 resolved 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        except OSError:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
            resolved = root  # 详细注释：保存 resolved 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        key = str(resolved).lower()  # 详细注释：保存 key 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        if key not in seen and root.exists():  # 详细注释：判断目标文件或目录是否存在，并根据存在状态决定使用默认路径还是进入备用逻辑。
            seen.add(key)  # 详细注释：把已经使用过的搜索根目录加入集合，避免重复扫描同一个路径。
            unique_roots.append(root)  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
    return unique_roots  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def find_file(file_name: str, preferred_dirs: Iterable[Path]) -> Optional[Path]:  # 详细注释：先检查首选目录，再在候选根目录递归搜索指定文件。
    for directory in preferred_dirs:  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        direct = directory / file_name  # 详细注释：保存 direct 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        if direct.exists():  # 详细注释：判断目标文件或目录是否存在，并根据存在状态决定使用默认路径还是进入备用逻辑。
            return direct  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for root in candidate_search_roots():  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        for path in safe_rglob(root, file_name):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
            return path  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    return None  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def infer_project_root(  # 详细注释：根据模型、metadata 和 class_map 的实际位置反推出项目根目录。
    model_path: Path,  # 详细注释：声明函数参数 model_path 的类型，调用该函数时需要传入对应类型的数据。
    metadata_path: Path,  # 详细注释：声明函数参数 metadata_path 的类型，调用该函数时需要传入对应类型的数据。
    class_map_path: Path,  # 详细注释：声明函数参数 class_map_path 的类型，调用该函数时需要传入对应类型的数据。
) -> Path:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    if DEFAULT_PROJECT_ROOT.exists():  # 详细注释：判断目标文件或目录是否存在，并根据存在状态决定使用默认路径还是进入备用逻辑。
        return DEFAULT_PROJECT_ROOT  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for path in (metadata_path, class_map_path):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        if path.parent.name.lower() == "outputs":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            fgvc_dir = path.parent.parent  # 详细注释：保存 fgvc_dir 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            if fgvc_dir.name == "fgvc_faster_rcnn":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
                return fgvc_dir.parent  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    run_dir = model_path.parent  # 详细注释：保存最终确认的训练结果目录。
    if run_dir.parent.name.lower() == "runs":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return run_dir.parent.parent.parent  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    return Path(__file__).resolve().parent  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def locate_paths() -> Dict[str, Path]:  # 详细注释：检查默认路径并自动定位模型权重、元数据表和类别映射表。
    print_header("1. 检查并规范项目路径")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    path_checks = {  # 详细注释：保存需要检查的默认项目路径及其说明，用于逐项输出存在状态。
        "项目根目录": DEFAULT_PROJECT_ROOT,  # 详细注释：在字典中写入 项目根目录 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "CUB 数据集目录": DEFAULT_DATASET_ROOT,  # 详细注释：在字典中写入 CUB 数据集目录 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "数据检查输出目录": DEFAULT_OUTPUTS_DIR,  # 详细注释：在字典中写入 数据检查输出目录 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "训练结果目录": DEFAULT_RUN_DIR,  # 详细注释：在字典中写入 训练结果目录 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
    }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
    for name, path in path_checks.items():  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        print(f"{name}: {path} -> {'存在' if path.exists() else '不存在，将自动搜索'}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    model_path = find_file(MODEL_FILE_NAME, [DEFAULT_RUN_DIR])  # 详细注释：保存最终定位到的 best_model.pth 路径。
    metadata_path = find_file(METADATA_FILE_NAME, [DEFAULT_OUTPUTS_DIR])  # 详细注释：保存最终定位到的 cub_20classes_metadata.csv 路径。
    class_map_path = find_file(CLASS_MAP_FILE_NAME, [DEFAULT_OUTPUTS_DIR])  # 详细注释：保存最终定位到的 class_map_20classes.csv 路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    missing = []  # 详细注释：保存自动搜索后仍未找到的关键文件名。
    if model_path is None:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        missing.append(MODEL_FILE_NAME)  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
    if metadata_path is None:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        missing.append(METADATA_FILE_NAME)  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
    if class_map_path is None:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        missing.append(CLASS_MAP_FILE_NAME)  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
    if missing:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        raise FileNotFoundError(  # 详细注释：主动抛出文件缺失错误，并说明缺少哪个关键文件，方便用户修复路径。
            "未找到关键文件："  # 详细注释：处理代码片段 '"未找到关键文件："'，这一片段是当前函数调用、数据结构或控制流程的一部分。
            + "、".join(missing)  # 详细注释：处理代码片段 '+ "、".join(missing)'，这一片段是当前函数调用、数据结构或控制流程的一部分。
            + "。请确认项目目录、训练结果目录和 outputs 目录是否存在。"  # 详细注释：处理代码片段 '+ "。请确认项目目录、训练结果目录和 outputs 目录是否存在。"'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    project_root = infer_project_root(model_path, metadata_path, class_map_path)  # 详细注释：保存最终确认的项目根目录。
    dataset_root = project_root / "CUB_200_2011" / "CUB_200_2011"  # 详细注释：保存最终确认的数据集根目录。
    outputs_dir = metadata_path.parent  # 详细注释：保存最终确认的数据检查输出目录。
    run_dir = model_path.parent  # 详细注释：保存最终确认的训练结果目录。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    print("\n实际使用路径：")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"项目根目录：{project_root}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"CUB 数据集目录：{dataset_root}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"outputs 目录：{outputs_dir}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"训练结果目录：{run_dir}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"模型权重：{model_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"元数据 CSV：{metadata_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"类别映射 CSV：{class_map_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    return {  # 详细注释：开始返回字典结果，把多个路径、指标或配置统一交给调用方使用。
        "project_root": project_root,  # 详细注释：在字典中写入 project_root 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "dataset_root": dataset_root,  # 详细注释：在字典中写入 dataset_root 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "outputs_dir": outputs_dir,  # 详细注释：在字典中写入 outputs_dir 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "run_dir": run_dir,  # 详细注释：在字典中写入 run_dir 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "model_path": model_path,  # 详细注释：在字典中写入 model_path 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "metadata_path": metadata_path,  # 详细注释：在字典中写入 metadata_path 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "class_map_path": class_map_path,  # 详细注释：在字典中写入 class_map_path 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
    }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def ensure_final_dirs(project_root: Path) -> Dict[str, Path]:  # 详细注释：创建 final_results 及其子目录，保证预测图、论文图和表格有固定保存位置。
    final_dir = project_root / "final_results"  # 详细注释：保存 final_results 根目录，所有最终材料都集中放在这里。
    single_dir = final_dir / "single_predictions"  # 详细注释：保存单张预测可视化图片目录。
    figures_dir = final_dir / "paper_figures"  # 详细注释：保存项目书和 PPT 可用图片目录。
    tables_dir = final_dir / "tables"  # 详细注释：保存最终 CSV 表格目录。
    for directory in (final_dir, single_dir, figures_dir, tables_dir):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        directory.mkdir(parents=True, exist_ok=True)  # 详细注释：创建目标目录，并允许父目录不存在时一起创建，保证后续保存文件不会失败。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    print_header("2. 创建最终结果目录")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
    print(f"final_results 目录：{final_dir}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"single_predictions：{single_dir}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"paper_figures：{figures_dir}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"tables：{tables_dir}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    return {  # 详细注释：开始返回字典结果，把多个路径、指标或配置统一交给调用方使用。
        "final_dir": final_dir,  # 详细注释：在字典中写入 final_dir 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "single_dir": single_dir,  # 详细注释：在字典中写入 single_dir 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "figures_dir": figures_dir,  # 详细注释：在字典中写入 figures_dir 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "tables_dir": tables_dir,  # 详细注释：在字典中写入 tables_dir 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
    }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def normalize_class_name(name: object) -> str:  # 详细注释：清理类别名称字符串，避免类别名中存在多余空格影响展示。
    return str(name).strip()  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def build_class_maps(class_map_df: pd.DataFrame) -> Dict[int, str]:  # 详细注释：读取类别映射表，构造类别编号到鸟类名称的字典。
    if "new_class_id" in class_map_df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        id_col = "new_class_id"  # 详细注释：保存类别映射表中实际使用的类别编号列名。
    elif "class_id" in class_map_df.columns:  # 详细注释：当前一个条件不满足时继续判断该条件，选择对应的模型或路径处理方式。
        id_col = "class_id"  # 详细注释：保存类别映射表中实际使用的类别编号列名。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        raise ValueError("class_map_20classes.csv 缺少 new_class_id 或 class_id 字段。")  # 详细注释：主动抛出参数或数据格式错误，说明当前输入不符合模型或脚本要求。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if "class_name" not in class_map_df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        raise ValueError("class_map_20classes.csv 缺少 class_name 字段。")  # 详细注释：主动抛出参数或数据格式错误，说明当前输入不符合模型或脚本要求。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    class_id_to_name: Dict[int, str] = {}  # 详细注释：保存类别编号到鸟类名称的映射字典。
    for _, row in class_map_df.iterrows():  # 详细注释：逐行遍历 DataFrame，把表格中的类别、路径或预测结果整理成字典或输出文件。
        class_id_to_name[int(row[id_col])] = normalize_class_name(row["class_name"])  # 详细注释：把类别编号和鸟类名称写入字典，后续画图时可把数字标签显示成可读类别名。
    return class_id_to_name  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def build_model(num_classes: int, image_min_size: int, image_max_size: int) -> torch.nn.Module:  # 详细注释：构建 Faster R-CNN 检测模型，并把最后输出层改成适合当前鸟类类别数。
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
        weights=None,  # 详细注释：控制 torchvision 是否加载检测模型预训练权重；这里按训练脚本需求选择默认权重或空权重。
        weights_backbone=None,  # 详细注释：控制骨干网络是否加载预训练权重，离线或复现实验时可设为 None。
        min_size=image_min_size,  # 详细注释：把模型输入图片短边约束到训练时使用的尺寸，保证训练和推理尺度一致。
        max_size=image_max_size,  # 详细注释：限制模型输入图片长边，防止大图占用过多显存。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
    in_features = model.roi_heads.box_predictor.cls_score.in_features  # 详细注释：读取原检测头输入特征维度，替换输出层时必须保持输入维度一致。
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)  # 详细注释：把 Faster R-CNN 原来的检测头替换成当前 20 类鸟加背景类的新输出头。
    return model  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def load_checkpoint(path: Path) -> Dict[str, object]:  # 详细注释：从磁盘加载 PyTorch checkpoint，并兼容不同版本 torch.load 参数。
    try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
        return torch.load(path, map_location="cpu", weights_only=False)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    except TypeError:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
        return torch.load(path, map_location="cpu")  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def load_model(model_path: Path, class_count: int, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, object]]:  # 详细注释：构建模型结构、加载 best_model.pth 权重，并切换到推理模式。
    print_header("3. 加载 Faster R-CNN 模型")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
    checkpoint = load_checkpoint(model_path)  # 详细注释：保存从 best_model.pth 读取出的模型权重、类别数和训练配置信息。
    if not isinstance(checkpoint, dict):  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        raise ValueError(f"模型文件格式异常：{model_path}")  # 详细注释：主动抛出参数或数据格式错误，说明当前输入不符合模型或脚本要求。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    state_dict = checkpoint.get("model_state_dict", checkpoint)  # 详细注释：保存 checkpoint 中真正的模型参数字典，用于加载到模型结构。
    num_classes = int(checkpoint.get("num_classes", class_count + 1))  # 详细注释：把鸟类类别数加背景类传给检测头，使输出维度和当前任务类别一致。
    image_min_size = int(checkpoint.get("image_min_size", 512))  # 详细注释：保存模型训练时使用的输入最短边尺寸，预测时需要保持一致。
    image_max_size = int(checkpoint.get("image_max_size", 768))  # 详细注释：保存模型训练时使用的输入最长边尺寸，预测时需要保持一致。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    model = build_model(num_classes, image_min_size, image_max_size)  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
    model.load_state_dict(state_dict, strict=True)  # 详细注释：把 checkpoint 中的模型参数加载到当前 Faster R-CNN 结构中。
    model.to(device)  # 详细注释：把模型或图片张量移动到当前计算设备，确保 GPU/CPU 上的数据位置一致。
    model.eval()  # 详细注释：切换到评估模式，关闭训练专用行为，保证验证或预测结果稳定。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    print(f"模型加载成功：{model_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"模型类别数：{num_classes}（包含背景类 0）")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"输入尺寸配置：min_size={image_min_size}, max_size={image_max_size}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    return model, checkpoint  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def get_device() -> torch.device:  # 详细注释：检测 CUDA 是否可用，优先使用 GPU 推理，否则自动退回 CPU。
    if torch.cuda.is_available():  # 详细注释：判断当前设备是否为 CUDA GPU，用来决定是否启用 GPU 专属加速逻辑。
        return torch.device("cuda")  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    return torch.device("cpu")  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def device_name(device: torch.device) -> str:  # 详细注释：把当前推理设备转换成可读字符串，方便写入摘要和表格。
    if device.type == "cuda":  # 详细注释：判断当前设备是否为 CUDA GPU，用来决定是否启用 GPU 专属加速逻辑。
        return f"cuda: {torch.cuda.get_device_name(0)}"  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    return "cpu"  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def clean_bool_series(series: pd.Series) -> pd.Series:  # 详细注释：把 CSV 中 True、1、yes 等不同写法统一转换成布尔值。
    if series.dtype == bool:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return series  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    return series.astype(str).str.lower().isin(["true", "1", "yes", "y"])  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def resolve_image_path(row: pd.Series, dataset_root: Path) -> Path:  # 详细注释：优先使用 metadata 中的 full_path，失效时根据数据集目录重新拼接图片路径。
    full_path = Path(str(row.get("full_path", "")))  # 详细注释：保存 metadata 中记录的完整图片路径。
    if full_path.exists():  # 详细注释：判断目标文件或目录是否存在，并根据存在状态决定使用默认路径还是进入备用逻辑。
        return full_path  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    image_rel = str(row.get("image_path", "")).replace("/", "\\")  # 详细注释：保存图片相对路径，用于 full_path 失效时重新拼接。
    fallback = dataset_root / "images" / image_rel  # 详细注释：保存根据 dataset_root 和相对路径拼接出的备用图片路径。
    return fallback  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def prepare_test_samples(metadata_df: pd.DataFrame, dataset_root: Path, sample_num: int) -> pd.DataFrame:  # 详细注释：从 metadata 中筛选测试集图片，并随机抽取指定数量用于最终展示预测。
    required_cols = {"image_id", "x", "y", "w", "h", "new_class_id"}  # 详细注释：保存 required_cols 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
    missing = required_cols - set(metadata_df.columns)  # 详细注释：保存自动搜索后仍未找到的关键文件名。
    if missing:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        raise ValueError(f"cub_20classes_metadata.csv 缺少必要字段：{sorted(missing)}")  # 详细注释：主动抛出参数或数据格式错误，说明当前输入不符合模型或脚本要求。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    df = metadata_df.copy()  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
    if "exists" in df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        df = df[clean_bool_series(df["exists"])]  # 详细注释：保存当前函数中正在处理的 DataFrame 副本。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if "split" in df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        test_df = df[df["split"].astype(str).str.lower().eq("test")].copy()  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
    elif "is_train" in df.columns:  # 详细注释：当前一个条件不满足时继续判断该条件，选择对应的模型或路径处理方式。
        test_df = df[df["is_train"].astype(int).eq(0)].copy()  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        test_df = df.copy()  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
        print("提示：metadata 中未找到 split/is_train 字段，将从全部样本中抽取展示图片。")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    test_df["resolved_image_path"] = test_df.apply(lambda row: resolve_image_path(row, dataset_root), axis=1)  # 详细注释：处理代码片段 'test_df["resolved_image_path"] = test_df'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    test_df = test_df[test_df["resolved_image_path"].apply(lambda path: Path(path).exists())].copy()  # 详细注释：复制筛选后的 DataFrame，避免后续修改时影响原始表格数据。
    if test_df.empty:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        raise FileNotFoundError("测试集中没有找到可访问的图片文件，请检查 full_path 或数据集 images 目录。")  # 详细注释：主动抛出文件缺失错误，并说明缺少哪个关键文件，方便用户修复路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    n = min(sample_num, len(test_df))  # 详细注释：指定 pandas.sample 实际抽取的样本数量。
    return test_df.sample(n=n, random_state=SEED).reset_index(drop=True)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def clip_gt_box(row: pd.Series, image_size: Tuple[int, int]) -> torch.Tensor:  # 详细注释：把真实边界框裁剪到图片范围内，避免框坐标越界影响 IoU 和绘图。
    img_w, img_h = image_size  # 详细注释：保存当前图片宽度，用于裁剪边界框并处理水平翻转。；保存当前图片高度，用于裁剪边界框并防止坐标越界。
    x1 = max(0.0, float(row["x"]))  # 详细注释：保存真实框左上角 x 坐标，并限制不能小于图片左边界。
    y1 = max(0.0, float(row["y"]))  # 详细注释：保存真实框左上角 y 坐标，并限制不能小于图片上边界。
    x2 = min(float(img_w - 1), x1 + float(row["w"]))  # 详细注释：保存真实框右下角 x 坐标，并限制不能超过图片右边界。
    y2 = min(float(img_h - 1), y1 + float(row["h"]))  # 详细注释：保存真实框右下角 y 坐标，并限制不能超过图片下边界。
    if x2 <= x1:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        x2 = min(float(img_w - 1), x1 + 1.0)  # 详细注释：保存真实框右下角 x 坐标，并限制不能超过图片右边界。
    if y2 <= y1:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        y2 = min(float(img_h - 1), y1 + 1.0)  # 详细注释：保存真实框右下角 y 坐标，并限制不能超过图片下边界。
    return torch.tensor([x1, y1, x2, y2], dtype=torch.float32)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def load_font(size: int) -> ImageFont.ImageFont:  # 详细注释：尝试加载常见字体，保证预测图上的文字尽量清晰可读。
    for font_name in ("arial.ttf", "Calibri.ttf", "DejaVuSans.ttf"):  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
            return ImageFont.truetype(font_name, size=size)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
        except OSError:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
            continue  # 详细注释：跳过当前循环剩余步骤，继续处理下一个样本或下一个候选项。
    return ImageFont.load_default()  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:  # 详细注释：计算文字绘制后的宽高，用于控制标签背景框大小。
    bbox = draw.textbbox((0, 0), text, font=font)  # 详细注释：保存文字边界框，用于计算文字宽高。
    return bbox[2] - bbox[0], bbox[3] - bbox[1]  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def shrink_text_to_width(  # 详细注释：当类别名过长时自动缩小字体，避免文字超出图片边界。
    draw: ImageDraw.ImageDraw,  # 详细注释：声明函数参数 draw 的类型，调用该函数时需要传入对应类型的数据。
    text: str,  # 详细注释：声明函数参数 text 的类型，调用该函数时需要传入对应类型的数据。
    max_width: int,  # 详细注释：声明函数参数 max_width 的类型，调用该函数时需要传入对应类型的数据。
    start_size: int,  # 详细注释：声明函数参数 start_size 的类型，调用该函数时需要传入对应类型的数据。
    min_size: int = 14,  # 详细注释：定义带类型标注的变量 min_size，让代码更清楚地表达它保存的数据类型和用途。
) -> ImageFont.ImageFont:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    size = start_size  # 详细注释：保存当前尝试的字体大小。
    while size >= min_size:  # 详细注释：在条件满足时持续循环，常用于逐步缩小字体直到文字能放进图片。
        font = load_font(size)  # 详细注释：保存当前可用字体对象，用于在图片上绘制清晰文字。
        width, _ = text_size(draw, text, font)  # 详细注释：保存当前绘制框或文字的宽度。
        if width <= max_width:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            return font  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
        size -= 2  # 详细注释：处理代码片段 'size -= 2'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    return load_font(min_size)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def draw_labeled_box(  # 详细注释：在图片上绘制检测框和对应文字标签，包括颜色、位置和背景框。
    image: Image.Image,  # 详细注释：声明函数参数 image 的类型，调用该函数时需要传入对应类型的数据。
    box: torch.Tensor,  # 详细注释：声明函数参数 box 的类型，调用该函数时需要传入对应类型的数据。
    label: str,  # 详细注释：声明函数参数 label 的类型，调用该函数时需要传入对应类型的数据。
    color: Tuple[int, int, int],  # 详细注释：处理代码片段 'color: Tuple[int, int, int],'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    scale: float,  # 详细注释：声明函数参数 scale 的类型，调用该函数时需要传入对应类型的数据。
    prefer_above: bool,  # 详细注释：声明函数参数 prefer_above 的类型，调用该函数时需要传入对应类型的数据。
) -> None:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    draw = ImageDraw.Draw(image)  # 详细注释：创建 PIL 绘图对象，用于在图片上画红色真实框和绿色预测框。
    x1, y1, x2, y2 = [float(v) * scale for v in box.tolist()]  # 详细注释：保存真实框左上角 x 坐标，并限制不能小于图片左边界。；保存真实框左上角 y 坐标，并限制不能小于图片上边界。；保存真实框右下角 x 坐标，并限制不能超过图片右边界。；保存真实框右下角 y 坐标，并限制不能超过图片下边界。
    width = max(3, int(4 * scale))  # 详细注释：保存当前绘制框或文字的宽度。
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)  # 详细注释：在图片上绘制边界框，红色通常表示真实框，绿色通常表示模型预测框。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    margin = max(4, int(5 * scale))  # 详细注释：保存文字标签和边界框之间的留白距离。
    max_text_width = max(80, image.width - 2 * margin)  # 详细注释：保存标签文字允许占用的最大宽度，避免文字超出图片。
    font = shrink_text_to_width(draw, label, max_text_width, start_size=max(18, int(22 * scale)))  # 详细注释：保存当前可用字体对象，用于在图片上绘制清晰文字。
    text_w, text_h = text_size(draw, label, font)  # 详细注释：保存标签文字宽度，用于绘制白色背景框。；保存标签文字高度，用于绘制白色背景框。
    label_h = text_h + 2 * margin  # 详细注释：保存标签整体高度，包括文字高度和上下留白。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    text_x = min(max(margin, x1), image.width - text_w - 2 * margin)  # 详细注释：保存标签文字左上角横坐标。
    if prefer_above:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        text_y = y1 - label_h - margin  # 详细注释：保存标签文字左上角纵坐标。
        if text_y < margin:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            text_y = y1 + margin  # 详细注释：保存标签文字左上角纵坐标。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        text_y = y2 + margin  # 详细注释：保存标签文字左上角纵坐标。
        if text_y + label_h > image.height - margin:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
            text_y = y2 - label_h - margin  # 详细注释：保存标签文字左上角纵坐标。
    text_y = min(max(margin, text_y), image.height - label_h - margin)  # 详细注释：保存标签文字左上角纵坐标。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    bg = (255, 255, 255)  # 详细注释：保存标签背景颜色，通常使用白色提升文字可读性。
    draw.rectangle(  # 详细注释：在图片上绘制边界框，红色通常表示真实框，绿色通常表示模型预测框。
        [text_x - margin, text_y - margin, text_x + text_w + margin, text_y + text_h + margin],  # 详细注释：处理代码片段 '[text_x - margin, text_y - margin, text_'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        fill=bg,  # 详细注释：保存 fill 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        outline=color,  # 详细注释：保存 outline 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        width=max(1, int(1.5 * scale)),  # 详细注释：保存当前绘制框或文字的宽度。
    )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
    draw.text((text_x, text_y), label, fill=color, font=font)  # 详细注释：在图片上写入类别、置信度或 IoU，方便肉眼理解预测结果。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def save_prediction_image(  # 详细注释：保存单张高清预测结果图，同时展示红色真实框和绿色预测框。
    image: Image.Image,  # 详细注释：声明函数参数 image 的类型，调用该函数时需要传入对应类型的数据。
    gt_box: torch.Tensor,  # 详细注释：声明函数参数 gt_box 的类型，调用该函数时需要传入对应类型的数据。
    pred_box: Optional[torch.Tensor],  # 详细注释：声明函数参数 pred_box 的类型，调用该函数时需要传入对应类型的数据。
    gt_name: str,  # 详细注释：声明函数参数 gt_name 的类型，调用该函数时需要传入对应类型的数据。
    pred_name: str,  # 详细注释：声明函数参数 pred_name 的类型，调用该函数时需要传入对应类型的数据。
    pred_score: Optional[float],  # 详细注释：声明函数参数 pred_score 的类型，调用该函数时需要传入对应类型的数据。
    iou: Optional[float],  # 详细注释：声明函数参数 iou 的类型，调用该函数时需要传入对应类型的数据。
    save_path: Path,  # 详细注释：声明函数参数 save_path 的类型，调用该函数时需要传入对应类型的数据。
) -> None:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    save_path.parent.mkdir(parents=True, exist_ok=True)  # 详细注释：创建目标目录，并允许父目录不存在时一起创建，保证后续保存文件不会失败。
    img_w, img_h = image.size  # 详细注释：保存当前图片宽度，用于裁剪边界框并处理水平翻转。；保存当前图片高度，用于裁剪边界框并防止坐标越界。
    scale = max(1.0, 1200.0 / max(img_w, img_h))  # 详细注释：保存 scale 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
    render_size = (int(round(img_w * scale)), int(round(img_h * scale)))  # 详细注释：保存高清预测图的输出尺寸。
    render = image.resize(render_size, Image.Resampling.LANCZOS)  # 详细注释：保存缩放后的高清图片副本，用于绘制结果并保存。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    gt_label = f"GT: {gt_name}"  # 详细注释：保存真实类别显示文本或编号。
    draw_labeled_box(render, gt_box, gt_label, (220, 0, 0), scale, prefer_above=True)  # 详细注释：处理代码片段 'draw_labeled_box(render, gt_box, gt_labe'，这一片段是当前函数调用、数据结构或控制流程的一部分。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    if pred_box is not None and pred_score is not None and iou is not None:  # 详细注释：根据 IoU 是否达到阈值判断预测框位置是否合格。
        pred_label = f"Pred: {pred_name} | Score: {pred_score:.3f} | IoU: {iou:.3f}"  # 详细注释：保存预测类别显示文本或编号。
        draw_labeled_box(render, pred_box, pred_label, (0, 150, 0), scale, prefer_above=False)  # 详细注释：处理代码片段 'draw_labeled_box(render, pred_box, pred_'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        draw = ImageDraw.Draw(render)  # 详细注释：创建 PIL 绘图对象，用于在图片上画红色真实框和绿色预测框。
        label = "Pred: no prediction"  # 详细注释：保存 label 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        font = load_font(max(20, int(22 * scale)))  # 详细注释：保存当前可用字体对象，用于在图片上绘制清晰文字。
        margin = max(8, int(10 * scale))  # 详细注释：保存文字标签和边界框之间的留白距离。
        text_w, text_h = text_size(draw, label, font)  # 详细注释：保存标签文字宽度，用于绘制白色背景框。；保存标签文字高度，用于绘制白色背景框。
        draw.rectangle(  # 详细注释：在图片上绘制边界框，红色通常表示真实框，绿色通常表示模型预测框。
            [margin, margin, margin + text_w + 2 * margin, margin + text_h + 2 * margin],  # 详细注释：处理代码片段 '[margin, margin, margin + text_w + 2 * m'，这一片段是当前函数调用、数据结构或控制流程的一部分。
            fill=(255, 255, 255),  # 详细注释：保存 fill 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            outline=(0, 150, 0),  # 详细注释：保存 outline 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            width=max(2, int(2 * scale)),  # 详细注释：保存当前绘制框或文字的宽度。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
        draw.text((2 * margin, 2 * margin), label, fill=(0, 150, 0), font=font)  # 详细注释：在图片上写入类别、置信度或 IoU，方便肉眼理解预测结果。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    render.save(save_path, quality=95, dpi=(300, 300))  # 详细注释：把绘制好的图片保存到磁盘，供实验报告、PPT 或结果检查使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
@torch.no_grad()  # 详细注释：关闭梯度计算，验证和预测阶段不更新模型参数，从而减少显存占用并加快速度。
def run_single_predictions(  # 详细注释：对随机测试样本逐张推理，保存预测图并收集预测汇总表数据。
    model: torch.nn.Module,  # 详细注释：声明函数参数 model 的类型，调用该函数时需要传入对应类型的数据。
    samples_df: pd.DataFrame,  # 详细注释：声明函数参数 samples_df 的类型，调用该函数时需要传入对应类型的数据。
    class_id_to_name: Dict[int, str],  # 详细注释：处理代码片段 'class_id_to_name: Dict[int, str],'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    device: torch.device,  # 详细注释：声明函数参数 device 的类型，调用该函数时需要传入对应类型的数据。
    single_dir: Path,  # 详细注释：声明函数参数 single_dir 的类型，调用该函数时需要传入对应类型的数据。
) -> pd.DataFrame:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    print_header("4. 随机抽取测试集图片并生成单图预测")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
    rows: List[Dict[str, object]] = []  # 详细注释：保存即将写入 CSV 的多行结果记录。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    for idx, row in samples_df.iterrows():  # 详细注释：逐行遍历 DataFrame，把表格中的类别、路径或预测结果整理成字典或输出文件。
        image_path = Path(row["resolved_image_path"])  # 详细注释：把字符串路径转换为 Path 对象，方便后续拼接路径、判断存在和读写文件。
        image = Image.open(image_path).convert("RGB")  # 详细注释：保存当前样本图片，后续会转换为 RGB 或 Tensor 送入模型。
        gt_box = clip_gt_box(row, image.size)  # 详细注释：保存当前图片的真实边界框，用于和预测框计算 IoU。
        gt_label = int(row["new_class_id"])  # 详细注释：保存真实类别显示文本或编号。
        gt_name = class_id_to_name.get(gt_label, str(gt_label))  # 详细注释：根据真实类别编号查到鸟类名称，用于可视化标题。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        tensor = F.to_tensor(image).to(device)  # 详细注释：保存 tensor 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        output = model([tensor])[0]  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        pred_box: Optional[torch.Tensor] = None  # 详细注释：保存模型置信度最高的预测框，用于绘图和 IoU 计算。
        pred_label: Optional[int] = None  # 详细注释：保存预测类别显示文本或编号。
        pred_name = "no_prediction"  # 详细注释：根据预测类别编号查到鸟类名称，用于可视化标题。
        pred_score: Optional[float] = None  # 详细注释：保存模型对最高置信度预测框的置信度分数。
        iou: Optional[float] = None  # 详细注释：保存预测框和真实框的交并比，衡量定位结果是否准确。
        is_correct = False  # 详细注释：保存 is_correct 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        if len(output["boxes"]) > 0:  # 详细注释：判断模型是否输出预测框，没有预测框时统计为漏检并跳过当前样本后续计算。
            pred_box = output["boxes"][0].detach().cpu()  # 详细注释：保存模型置信度最高的预测框，用于绘图和 IoU 计算。
            pred_label = int(output["labels"][0].detach().cpu())  # 详细注释：保存预测类别显示文本或编号。
            pred_name = class_id_to_name.get(pred_label, str(pred_label))  # 详细注释：根据预测类别编号查到鸟类名称，用于可视化标题。
            pred_score = float(output["scores"][0].detach().cpu())  # 详细注释：保存模型对最高置信度预测框的置信度分数。
            iou = float(box_iou(pred_box.unsqueeze(0), gt_box.unsqueeze(0))[0, 0])  # 详细注释：保存预测框和真实框的交并比，衡量定位结果是否准确。
            is_correct = bool(iou >= 0.5 and pred_label == gt_label)  # 详细注释：保存 is_correct 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        save_name = f"prediction_{idx + 1:02d}_image_{int(row['image_id'])}.jpg"  # 详细注释：保存单张预测图的文件名，包含序号和 image_id。
        save_path = single_dir / save_name  # 详细注释：保存当前输出文件的完整路径。
        save_prediction_image(  # 详细注释：处理代码片段 'save_prediction_image('，这一片段是当前函数调用、数据结构或控制流程的一部分。
            image=image,  # 详细注释：保存当前样本图片，后续会转换为 RGB 或 Tensor 送入模型。
            gt_box=gt_box,  # 详细注释：保存当前图片的真实边界框，用于和预测框计算 IoU。
            pred_box=pred_box,  # 详细注释：保存模型置信度最高的预测框，用于绘图和 IoU 计算。
            gt_name=gt_name,  # 详细注释：根据真实类别编号查到鸟类名称，用于可视化标题。
            pred_name=pred_name,  # 详细注释：根据预测类别编号查到鸟类名称，用于可视化标题。
            pred_score=pred_score,  # 详细注释：保存模型对最高置信度预测框的置信度分数。
            iou=iou,  # 详细注释：保存预测框和真实框的交并比，衡量定位结果是否准确。
            save_path=save_path,  # 详细注释：保存当前输出文件的完整路径。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        rows.append(  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
            {  # 详细注释：开始构造字典对象，里面会保存模型权重、训练配置或日志字段。
                "index": idx + 1,  # 详细注释：在字典中写入 index 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "image_id": int(row["image_id"]),  # 详细注释：在 target 字典中保存图片编号，方便追踪当前样本来源。
                "image_path": str(image_path),  # 详细注释：在字典中写入 image_path 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "gt_label": gt_label,  # 详细注释：在字典中写入 gt_label 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "gt_name": gt_name,  # 详细注释：在字典中写入 gt_name 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "pred_label": "" if pred_label is None else pred_label,  # 详细注释：在字典中写入 pred_label 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "pred_name": pred_name,  # 详细注释：在字典中写入 pred_name 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "pred_score": "" if pred_score is None else pred_score,  # 详细注释：在字典中写入 pred_score 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "iou": "" if iou is None else iou,  # 详细注释：在字典中写入 iou 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "is_correct": is_correct,  # 详细注释：在字典中写入 is_correct 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
                "save_path": str(save_path),  # 详细注释：在字典中写入 save_path 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
            }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
        print(f"[{idx + 1:02d}/{len(samples_df)}] 已保存：{save_path.name}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    return pd.DataFrame(rows)  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def copy_paper_figures(outputs_dir: Path, run_dir: Path, figures_dir: Path) -> List[str]:  # 详细注释：把数据样例图、loss 曲线和训练预测图复制到论文/PPT 图片目录。
    print_header("5. 复制项目书和 PPT 可用图")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
    figure_map = [  # 详细注释：保存原始图文件和目标重命名文件之间的对应关系。
        (outputs_dir / "01_dataset_check_samples.jpg", "figure_01_dataset_samples.jpg"),  # 详细注释：处理代码片段 '(outputs_dir / "01_dataset_check_samples'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        (run_dir / "loss_curve.png", "figure_02_loss_curve.png"),  # 详细注释：处理代码片段 '(run_dir / "loss_curve.png", "figure_02_'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        (run_dir / "best_predictions.jpg", "figure_03_best_predictions.jpg"),  # 详细注释：处理代码片段 '(run_dir / "best_predictions.jpg", "figu'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        (run_dir / "final_predictions.jpg", "figure_04_final_predictions.jpg"),  # 详细注释：处理代码片段 '(run_dir / "final_predictions.jpg", "fig'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    ]  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    copied: List[str] = []  # 详细注释：保存成功复制到 paper_figures 目录的图片文件名。
    for src, dst_name in figure_map:  # 详细注释：遍历当前数据集合，对每个元素执行相同的检查、转换或保存逻辑。
        dst = figures_dir / dst_name  # 详细注释：保存 dst 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        if src.exists():  # 详细注释：判断目标文件或目录是否存在，并根据存在状态决定使用默认路径还是进入备用逻辑。
            shutil.copy2(src, dst)  # 详细注释：处理代码片段 'shutil.copy2(src, dst)'，这一片段是当前函数调用、数据结构或控制流程的一部分。
            copied.append(dst_name)  # 详细注释：把当前整理好的元素追加到列表中，供后续生成表格、路径集合或结果汇总。
            print(f"已复制：{src.name} -> {dst_name}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
            print(f"警告：未找到图像文件，跳过复制：{src}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    return copied  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def numeric_value(df: pd.DataFrame, column: str, mode: str) -> object:  # 详细注释：从日志表指定列中取最大值、最小值或最后一轮数值，用于生成实验汇总。
    if df.empty or column not in df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return ""  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    values = pd.to_numeric(df[column], errors="coerce").dropna()  # 详细注释：保存表格列中转换成功的数值，用于求最大、最小或最后一项。
    if values.empty:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return ""  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    if mode == "min":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return float(values.min())  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    if mode == "max":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return float(values.max())  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    if mode == "last":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return float(values.iloc[-1])  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    raise ValueError(f"未知统计模式：{mode}")  # 详细注释：主动抛出参数或数据格式错误，说明当前输入不符合模型或脚本要求。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def count_split(metadata_df: pd.DataFrame, split: str) -> int:  # 详细注释：统计训练集或测试集图片数量，用于写入 experiment_summary.csv。
    if "split" in metadata_df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        return int(metadata_df["split"].astype(str).str.lower().eq(split).sum())  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    if "is_train" in metadata_df.columns:  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        flag = 1 if split == "train" else 0  # 详细注释：保存训练/测试划分对应的 is_train 数值。
        return int(metadata_df["is_train"].astype(int).eq(flag).sum())  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
    return 0  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def generate_tables(  # 详细注释：清洗训练日志和验证日志，并生成课程报告可直接使用的实验汇总表。
    metadata_df: pd.DataFrame,  # 详细注释：声明函数参数 metadata_df 的类型，调用该函数时需要传入对应类型的数据。
    class_map_df: pd.DataFrame,  # 详细注释：声明函数参数 class_map_df 的类型，调用该函数时需要传入对应类型的数据。
    checkpoint: Dict[str, object],  # 详细注释：处理代码片段 'checkpoint: Dict[str, object],'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    train_log_path: Path,  # 详细注释：声明函数参数 train_log_path 的类型，调用该函数时需要传入对应类型的数据。
    val_metrics_path: Path,  # 详细注释：声明函数参数 val_metrics_path 的类型，调用该函数时需要传入对应类型的数据。
    tables_dir: Path,  # 详细注释：声明函数参数 tables_dir 的类型，调用该函数时需要传入对应类型的数据。
    device: torch.device,  # 详细注释：声明函数参数 device 的类型，调用该函数时需要传入对应类型的数据。
) -> Dict[str, object]:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    print_header("6. 读取训练日志并生成汇总表")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
    if not train_log_path.exists():  # 详细注释：检查关键路径或文件是否缺失，缺失时给出清晰提示，避免后续读取时报错难以定位。
        raise FileNotFoundError(f"找不到训练日志：{train_log_path}")  # 详细注释：主动抛出文件缺失错误，并说明缺少哪个关键文件，方便用户修复路径。
    if not val_metrics_path.exists():  # 详细注释：检查关键路径或文件是否缺失，缺失时给出清晰提示，避免后续读取时报错难以定位。
        raise FileNotFoundError(f"找不到验证指标日志：{val_metrics_path}")  # 详细注释：主动抛出文件缺失错误，并说明缺少哪个关键文件，方便用户修复路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    train_log_df = read_csv_robust(train_log_path)  # 详细注释：保存读取后的训练日志表。
    val_metrics_df = read_csv_robust(val_metrics_path)  # 详细注释：保存读取后的验证指标表。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    training_clean_path = tables_dir / "training_log_clean.csv"  # 详细注释：保存清洗后训练日志 CSV 的输出路径。
    validation_clean_path = tables_dir / "validation_metrics_clean.csv"  # 详细注释：保存清洗后验证指标 CSV 的输出路径。
    train_log_df.to_csv(training_clean_path, index=False, encoding="utf-8-sig")  # 详细注释：把 DataFrame 保存成 CSV 文件，并使用 utf-8-sig 方便 Excel 正常打开中文。
    val_metrics_df.to_csv(validation_clean_path, index=False, encoding="utf-8-sig")  # 详细注释：把 DataFrame 保存成 CSV 文件，并使用 utf-8-sig 方便 Excel 正常打开中文。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    # 说明：best_* 指标从日志列中取最大值，final_* 指标取最后一轮；
    # best_train_loss 取训练损失最小值，final_train_loss 取最后一轮训练损失。
    model_name = str(checkpoint.get("model_name", "resnet50"))  # 详细注释：保存 checkpoint 中记录的模型名称，用于写入实验汇总。
    if model_name.lower() == "resnet50":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        backbone = "ResNet50-FPN"  # 详细注释：保存骨干网络名称，例如 ResNet50-FPN。
    elif model_name.lower() == "mobilenet":  # 详细注释：当前一个条件不满足时继续判断该条件，选择对应的模型或路径处理方式。
        backbone = "MobileNetV3-FPN"  # 详细注释：保存骨干网络名称，例如 ResNet50-FPN。
    else:  # 详细注释：当前面条件都不满足时进入默认处理分支，保证流程有兜底逻辑。
        backbone = model_name  # 详细注释：保存骨干网络名称，例如 ResNet50-FPN。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    epochs = numeric_value(train_log_df, "epoch", "max")  # 详细注释：保存训练轮数，优先从日志最大 epoch 推断。
    if epochs == "":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
        epochs = checkpoint.get("epoch", "")  # 详细注释：保存训练轮数，优先从日志最大 epoch 推断。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    summary = {  # 详细注释：保存最终摘要或实验汇总信息。
        "dataset_name": "CUB_200_2011 selected 20 classes",  # 详细注释：在字典中写入 dataset_name 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "selected_classes": int(len(class_map_df)),  # 详细注释：在字典中写入 selected_classes 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "total_images": int(len(metadata_df)),  # 详细注释：在字典中写入 total_images 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "train_images": count_split(metadata_df, "train"),  # 详细注释：在字典中写入 train_images 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "test_images": count_split(metadata_df, "test"),  # 详细注释：在字典中写入 test_images 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "model": "Faster R-CNN",  # 详细注释：在字典中写入 model 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "backbone": backbone,  # 详细注释：在字典中写入 backbone 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "epochs": int(epochs) if epochs != "" else "",  # 详细注释：在字典中写入 epochs 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "best_train_loss": numeric_value(train_log_df, "train_loss", "min"),  # 详细注释：在字典中写入 best_train_loss 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "final_train_loss": numeric_value(train_log_df, "train_loss", "last"),  # 详细注释：在字典中写入 final_train_loss 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "best_loc_acc_iou50": numeric_value(val_metrics_df, "loc_acc_iou50", "max"),  # 详细注释：在字典中写入 best_loc_acc_iou50 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "best_cls_top1_acc": numeric_value(val_metrics_df, "cls_top1_acc", "max"),  # 详细注释：在字典中写入 best_cls_top1_acc 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "best_det_acc_iou50_cls": numeric_value(val_metrics_df, "det_acc_iou50_cls", "max"),  # 详细注释：在字典中写入 best_det_acc_iou50_cls 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "final_loc_acc_iou50": numeric_value(val_metrics_df, "loc_acc_iou50", "last"),  # 详细注释：在字典中写入 final_loc_acc_iou50 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "final_cls_top1_acc": numeric_value(val_metrics_df, "cls_top1_acc", "last"),  # 详细注释：在字典中写入 final_cls_top1_acc 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "final_det_acc_iou50_cls": numeric_value(val_metrics_df, "det_acc_iou50_cls", "last"),  # 详细注释：在字典中写入 final_det_acc_iou50_cls 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "no_prediction_rate": numeric_value(val_metrics_df, "no_pred_rate", "last"),  # 详细注释：在字典中写入 no_prediction_rate 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "device": device_name(device),  # 详细注释：在字典中写入 device 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
    }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    experiment_summary_path = tables_dir / "experiment_summary.csv"  # 详细注释：保存 experiment_summary.csv 的输出路径。
    pd.DataFrame([summary]).to_csv(experiment_summary_path, index=False, encoding="utf-8-sig")  # 详细注释：把 DataFrame 保存成 CSV 文件，并使用 utf-8-sig 方便 Excel 正常打开中文。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    print(f"已生成：{training_clean_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"已生成：{validation_clean_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    print(f"已生成：{experiment_summary_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
    return summary  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def write_prediction_summary(  # 详细注释：根据 30 张展示样本预测结果生成最终文字摘要。
    prediction_df: pd.DataFrame,  # 详细注释：声明函数参数 prediction_df 的类型，调用该函数时需要传入对应类型的数据。
    final_dir: Path,  # 详细注释：声明函数参数 final_dir 的类型，调用该函数时需要传入对应类型的数据。
    model_path: Path,  # 详细注释：声明函数参数 model_path 的类型，调用该函数时需要传入对应类型的数据。
    device: torch.device,  # 详细注释：声明函数参数 device 的类型，调用该函数时需要传入对应类型的数据。
) -> Dict[str, float]:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    total = int(len(prediction_df))  # 详细注释：统计已经评估的验证或展示样本数量。
    correct = int(prediction_df["is_correct"].astype(bool).sum()) if total > 0 else 0  # 详细注释：保存预测正确的样本数量。
    accuracy = correct / max(total, 1)  # 详细注释：保存展示样本检测准确率。
    iou_values = pd.to_numeric(prediction_df["iou"], errors="coerce").dropna()  # 详细注释：保存预测汇总表中可用于求平均的 IoU 数值。
    score_values = pd.to_numeric(prediction_df["pred_score"], errors="coerce").dropna()  # 详细注释：保存预测汇总表中可用于求平均的置信度数值。
    mean_iou = float(iou_values.mean()) if not iou_values.empty else 0.0  # 详细注释：保存展示样本的平均 IoU。
    mean_score = float(score_values.mean()) if not score_values.empty else 0.0  # 详细注释：保存展示样本的平均预测置信度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    summary_path = final_dir / "final_result_summary.txt"  # 详细注释：保存最终文字摘要文件路径。
    lines = [  # 详细注释：保存即将写入文本文件的每一行内容。
        "基于 Faster R-CNN 的细粒度鸟类目标检测与类别识别系统 - 最终预测摘要",  # 详细注释：处理代码片段 '"基于 Faster R-CNN 的细粒度鸟类目标检测与类别识别系统 - 最终预'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"使用模型路径：{model_path}",  # 详细注释：处理代码片段 'f"使用模型路径：{model_path}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"推理设备：{device_name(device)}",  # 详细注释：处理代码片段 'f"推理设备：{device_name(device)}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"测试展示图片数量：{total}",  # 详细注释：处理代码片段 'f"测试展示图片数量：{total}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"检测正确数量：{correct}",  # 详细注释：处理代码片段 'f"检测正确数量：{correct}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"展示样本检测准确率：{accuracy:.4f}",  # 详细注释：处理代码片段 'f"展示样本检测准确率：{accuracy:.4f}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"平均 IoU：{mean_iou:.4f}",  # 详细注释：处理代码片段 'f"平均 IoU：{mean_iou:.4f}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"平均置信度：{mean_score:.4f}",  # 详细注释：处理代码片段 'f"平均置信度：{mean_score:.4f}",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "图像标注说明：",  # 详细注释：处理代码片段 '"图像标注说明：",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "红色框：真实标注框 GT，并显示真实类别名。",  # 详细注释：处理代码片段 '"红色框：真实标注框 GT，并显示真实类别名。",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "绿色框：模型预测框 Pred，并显示预测类别名、预测置信度和 IoU 值。",  # 详细注释：处理代码片段 '"绿色框：模型预测框 Pred，并显示预测类别名、预测置信度和 IoU 值。",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    ]  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
    summary_path.write_text("\n".join(lines), encoding="utf-8-sig")  # 详细注释：把整理好的中文说明文本写入文件，作为最终结果摘要或 README。
    print(f"已生成最终摘要：{summary_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    return {  # 详细注释：开始返回字典结果，把多个路径、指标或配置统一交给调用方使用。
        "total": total,  # 详细注释：记录验证或展示样本总数，用作准确率分母。
        "correct": correct,  # 详细注释：在字典中写入 correct 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "accuracy": accuracy,  # 详细注释：在字典中写入 accuracy 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "mean_iou": mean_iou,  # 详细注释：在字典中写入 mean_iou 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
        "mean_score": mean_score,  # 详细注释：在字典中写入 mean_score 字段，后续会保存到日志、汇总表、checkpoint 或预测结果中。
    }  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def write_readme(  # 详细注释：生成中文 README，说明最终结果目录中文件的用途和查看方式。
    final_dir: Path,  # 详细注释：声明函数参数 final_dir 的类型，调用该函数时需要传入对应类型的数据。
    copied_figures: List[str],  # 详细注释：声明函数参数 copied_figures 的类型，调用该函数时需要传入对应类型的数据。
    experiment_summary: Dict[str, object],  # 详细注释：处理代码片段 'experiment_summary: Dict[str, object],'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    prediction_metrics: Dict[str, float],  # 详细注释：处理代码片段 'prediction_metrics: Dict[str, float],'，这一片段是当前函数调用、数据结构或控制流程的一部分。
) -> None:  # 详细注释：开启一个新的缩进代码块，下面缩进内容属于当前条件、循环或函数。
    readme_path = final_dir / "README_项目结果说明.txt"  # 详细注释：保存 README_项目结果说明.txt 的输出路径。
    lines = [  # 详细注释：保存即将写入文本文件的每一行内容。
        "《基于 Faster R-CNN 的细粒度鸟类目标检测与类别识别系统》项目结果说明",  # 详细注释：处理代码片段 '"《基于 Faster R-CNN 的细粒度鸟类目标检测与类别识别系统》项目结果'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "1. 项目名称",  # 详细注释：处理代码片段 '"1. 项目名称",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "本项目名称为：基于 Faster R-CNN 的细粒度鸟类目标检测与类别识别系统。",  # 详细注释：处理代码片段 '"本项目名称为：基于 Faster R-CNN 的细粒度鸟类目标检测与类别识别系'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "2. 数据集说明",  # 详细注释：处理代码片段 '"2. 数据集说明",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "本项目使用 CUB_200_2011 鸟类细粒度识别数据集，并选取其中 20 个鸟类类别进行目标检测与类别识别实验。元数据中包含图片路径、类别标签、训练/测试划分以及鸟类目标边界框。",  # 详细注释：处理代码片段 '"本项目使用 CUB_200_2011 鸟类细粒度识别数据集，并选取其中 20 '，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "3. 模型说明",  # 详细注释：处理代码片段 '"3. 模型说明",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "模型采用 Faster R-CNN 检测框架，骨干网络为 ResNet50-FPN。当前结果基于已训练完成的 best_model.pth 进行推理整理，没有重新训练模型。",  # 详细注释：处理代码片段 '"模型采用 Faster R-CNN 检测框架，骨干网络为 ResNet50-F'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "4. 已生成文件说明",  # 详细注释：处理代码片段 '"4. 已生成文件说明",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "final_result_summary.txt：最终预测摘要。",  # 详细注释：处理代码片段 '"final_result_summary.txt：最终预测摘要。",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "single_predictions：随机测试图片的单张预测可视化结果。",  # 详细注释：处理代码片段 '"single_predictions：随机测试图片的单张预测可视化结果。",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "paper_figures：项目书和 PPT 可直接使用的结果图。",  # 详细注释：处理代码片段 '"paper_figures：项目书和 PPT 可直接使用的结果图。",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "tables/single_prediction_summary.csv：30 张展示图片的预测明细。",  # 详细注释：处理代码片段 '"tables/single_prediction_summary.csv：30'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "tables/training_log_clean.csv：清洗后的训练日志。",  # 详细注释：处理代码片段 '"tables/training_log_clean.csv：清洗后的训练日志。'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "tables/validation_metrics_clean.csv：清洗后的验证指标。",  # 详细注释：处理代码片段 '"tables/validation_metrics_clean.csv：清洗后'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "tables/experiment_summary.csv：实验总体指标汇总。",  # 详细注释：处理代码片段 '"tables/experiment_summary.csv：实验总体指标汇总。'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "5. 如何查看预测结果",  # 详细注释：处理代码片段 '"5. 如何查看预测结果",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "进入 final_results/single_predictions 目录，逐张查看预测图。每张图中红色框表示真实标注框，绿色框表示模型预测框，同时给出真实类别、预测类别、预测置信度和 IoU。",  # 详细注释：处理代码片段 '"进入 final_results/single_predictions 目录，'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "6. 如何在项目书和 PPT 中使用这些图片",  # 详细注释：处理代码片段 '"6. 如何在项目书和 PPT 中使用这些图片",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "paper_figures 目录中的图片适合作为项目书和 PPT 的主要实验展示图。建议将数据集样例图用于数据集介绍，将 loss 曲线用于训练过程分析，将 best/final predictions 用于检测效果展示。",  # 详细注释：处理代码片段 '"paper_figures 目录中的图片适合作为项目书和 PPT 的主要实验展'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "7. 关键实验指标",  # 详细注释：处理代码片段 '"7. 关键实验指标",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"训练轮次：{experiment_summary.get('epochs', '')}",  # 详细注释：处理代码片段 'f"训练轮次：{experiment_summary.get(\'epochs\','，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"最终训练损失：{float(experiment_summary.get('final_train_loss', 0.0)):.4f}",  # 详细注释：处理代码片段 'f"最终训练损失：{float(experiment_summary.get(\''，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"最佳定位准确率 Loc Acc@IoU0.5：{float(experiment_summary.get('best_loc_acc_iou50', 0.0)):.4f}",  # 详细注释：处理代码片段 'f"最佳定位准确率 Loc Acc@IoU0.5：{float(experime'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"最佳分类 Top1 准确率：{float(experiment_summary.get('best_cls_top1_acc', 0.0)):.4f}",  # 详细注释：处理代码片段 'f"最佳分类 Top1 准确率：{float(experiment_summar'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"最佳检测准确率 Det Acc@IoU0.5+Cls：{float(experiment_summary.get('best_det_acc_iou50_cls', 0.0)):.4f}",  # 详细注释：处理代码片段 'f"最佳检测准确率 Det Acc@IoU0.5+Cls：{float(expe'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"展示样本检测准确率：{prediction_metrics['accuracy']:.4f}",  # 详细注释：处理代码片段 'f"展示样本检测准确率：{prediction_metrics[\'accurac'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"展示样本平均 IoU：{prediction_metrics['mean_iou']:.4f}",  # 详细注释：处理代码片段 'f"展示样本平均 IoU：{prediction_metrics[\'mean_i'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        f"展示样本平均置信度：{prediction_metrics['mean_score']:.4f}",  # 详细注释：处理代码片段 'f"展示样本平均置信度：{prediction_metrics[\'mean_sc'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "8. 注意事项",  # 详细注释：处理代码片段 '"8. 注意事项",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "本目录中的结果用于课程项目材料整理。脚本只进行推理、可视化和表格汇总，不会重新训练模型，不会移动原始数据集，也不会修改已有训练脚本。",  # 详细注释：处理代码片段 '"本目录中的结果用于课程项目材料整理。脚本只进行推理、可视化和表格汇总，不会重新'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "",  # 详细注释：处理代码片段 '"",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        "已复制到 paper_figures 的文件：",  # 详细注释：处理代码片段 '"已复制到 paper_figures 的文件：",'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    ]  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
    lines.extend([f"- {name}" for name in copied_figures] if copied_figures else ["- 未复制到图像文件，请检查原始输出目录。"])  # 详细注释：处理代码片段 'lines.extend([f"- {name}" for name in co'，这一片段是当前函数调用、数据结构或控制流程的一部分。
    readme_path.write_text("\n".join(lines), encoding="utf-8-sig")  # 详细注释：把整理好的中文说明文本写入文件，作为最终结果摘要或 README。
    print(f"已生成 README：{readme_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
def main() -> int:  # 详细注释：组织整个脚本的主流程，从读取数据到训练模型、验证指标、保存结果。
    random.seed(SEED)  # 详细注释：把随机种子写入对应库，尽量保证抽样、增强和训练过程可复现。
    torch.manual_seed(SEED)  # 详细注释：把随机种子写入对应库，尽量保证抽样、增强和训练过程可复现。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    try:  # 详细注释：开始尝试执行可能失败的操作，例如读取文件、加载字体或加载预训练权重。
        paths = locate_paths()  # 详细注释：保存自动定位到的项目路径、模型路径和 CSV 路径。
        final_paths = ensure_final_dirs(paths["project_root"])  # 详细注释：保存 final_results 及其子目录路径。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        print_header("3. 读取类别映射和元数据")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
        class_map_df = read_csv_robust(paths["class_map_path"])  # 详细注释：保存类别映射 CSV 的 DataFrame，用于建立类别编号和名称对应关系。
        metadata_df = read_csv_robust(paths["metadata_path"])  # 详细注释：保存 metadata_df 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        class_id_to_name = build_class_maps(class_map_df)  # 详细注释：保存类别编号到鸟类名称的映射字典。
        print(f"类别数量：{len(class_id_to_name)}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"元数据样本数：{len(metadata_df)}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        device = get_device()  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
        print(f"推理设备：{device_name(device)}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        model, checkpoint = load_model(paths["model_path"], len(class_id_to_name), device)  # 详细注释：把图片输入 Faster R-CNN 模型，得到预测框、预测类别和置信度。
        samples_df = prepare_test_samples(metadata_df, paths["dataset_root"], SAMPLE_NUM)  # 详细注释：保存 samples_df 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
        prediction_df = run_single_predictions(  # 详细注释：保存 30 张展示样本的预测结果明细表。
            model=model,  # 详细注释：保存当前构建或加载的 Faster R-CNN 检测模型对象。
            samples_df=samples_df,  # 详细注释：保存 samples_df 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            class_id_to_name=class_id_to_name,  # 详细注释：保存类别编号到鸟类名称的映射字典。
            device=device,  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
            single_dir=final_paths["single_dir"],  # 详细注释：保存单张预测可视化图片目录。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        prediction_summary_path = final_paths["tables_dir"] / "single_prediction_summary.csv"  # 详细注释：保存 single_prediction_summary.csv 的输出路径。
        prediction_df.to_csv(prediction_summary_path, index=False, encoding="utf-8-sig")  # 详细注释：把 DataFrame 保存成 CSV 文件，并使用 utf-8-sig 方便 Excel 正常打开中文。
        print(f"已生成单图预测汇总表：{prediction_summary_path}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        copied_figures = copy_paper_figures(  # 详细注释：保存成功复制的论文/PPT 图片文件名列表。
            outputs_dir=paths["outputs_dir"],  # 详细注释：保存最终确认的数据检查输出目录。
            run_dir=paths["run_dir"],  # 详细注释：保存最终确认的训练结果目录。
            figures_dir=final_paths["figures_dir"],  # 详细注释：保存项目书和 PPT 可用图片目录。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        experiment_summary = generate_tables(  # 详细注释：保存实验总体指标汇总字典。
            metadata_df=metadata_df,  # 详细注释：保存 metadata_df 这个中间结果，后面会继续用它完成数据表整理、模型训练、推理统计或文件输出。
            class_map_df=class_map_df,  # 详细注释：保存类别映射 CSV 的 DataFrame，用于建立类别编号和名称对应关系。
            checkpoint=checkpoint,  # 详细注释：保存从 best_model.pth 读取出的模型权重、类别数和训练配置信息。
            train_log_path=paths["run_dir"] / "train_log.csv",  # 详细注释：保存训练日志 CSV 的路径。
            val_metrics_path=paths["run_dir"] / "val_metrics.csv",  # 详细注释：保存验证指标 CSV 的路径。
            tables_dir=final_paths["tables_dir"],  # 详细注释：保存最终 CSV 表格目录。
            device=device,  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        prediction_metrics = write_prediction_summary(  # 详细注释：保存最终展示样本的准确率、平均 IoU 和平均置信度。
            prediction_df=prediction_df,  # 详细注释：保存 30 张展示样本的预测结果明细表。
            final_dir=final_paths["final_dir"],  # 详细注释：保存 final_results 根目录，所有最终材料都集中放在这里。
            model_path=paths["model_path"],  # 详细注释：保存最终定位到的 best_model.pth 路径。
            device=device,  # 详细注释：把模型或张量移动到指定计算设备，保证 GPU/CPU 数据位置一致。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        write_readme(  # 详细注释：处理代码片段 'write_readme('，这一片段是当前函数调用、数据结构或控制流程的一部分。
            final_dir=final_paths["final_dir"],  # 详细注释：保存 final_results 根目录，所有最终材料都集中放在这里。
            copied_figures=copied_figures,  # 详细注释：保存成功复制的论文/PPT 图片文件名列表。
            experiment_summary=experiment_summary,  # 详细注释：保存实验总体指标汇总字典。
            prediction_metrics=prediction_metrics,  # 详细注释：保存最终展示样本的准确率、平均 IoU 和平均置信度。
        )  # 详细注释：结束上一行开始的多行参数、列表或字典结构，保持代码语法完整。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
        print_header("运行完成")  # 详细注释：打印当前阶段标题，把路径检查、模型加载、预测生成等步骤在控制台分隔清楚。
        print("是否成功加载模型：是")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"是否使用 GPU：{'是' if device.type == 'cuda' else '否'}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"生成单图预测结果数量：{len(prediction_df)}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"展示样本检测准确率：{prediction_metrics['accuracy']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"平均 IoU：{prediction_metrics['mean_iou']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"平均置信度：{prediction_metrics['mean_score']:.4f}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print(f"所有结果已集中保存到：{final_paths['final_dir']}")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        return 0  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
    except Exception as exc:  # 详细注释：捕获异常并进入备用处理逻辑，避免脚本因为单个问题直接中断。
        print("\n运行失败：", exc)  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        print("详细错误如下，便于定位和修复：")  # 详细注释：在控制台输出当前状态、路径、指标或错误信息，方便观察脚本执行进度。
        traceback.print_exc()  # 详细注释：处理代码片段 'traceback.print_exc()'，这一片段是当前函数调用、数据结构或控制流程的一部分。
        return 1  # 详细注释：返回当前函数处理结果，供主流程或其他函数继续使用。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
# 详细注释：这里留出空行，用来分隔不同代码块，让数据处理、训练或预测流程更清楚。
if __name__ == "__main__":  # 详细注释：根据当前条件选择不同处理分支，保证脚本能处理不同数据或运行环境。
    sys.exit(main())  # 详细注释：处理代码片段 'sys.exit(main())'，这一片段是当前函数调用、数据结构或控制流程的一部分。
