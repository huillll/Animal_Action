# Animal Action Recognition via Skeleton Keypoint Detection

<div align="center">
  <h3>Pig Behavior Analysis System based on YOLOX + HRNet + ST-GCN</h3>
  
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7+-ee4c2c.svg)](https://pytorch.org/)
[![MMPose](https://img.shields.io/badge/MMPose-master-green.svg)](https://github.com/open-mmlab/mmpose)

</div>

本项目是一个基于骨架关键点的**动物行为识别系统**，主要用于猪的行为分析。通过以下三个阶段实现：

1. 🎯 **目标检测**: 使用 YOLOX 检测动物位置
2. 🔍 **姿态估计**: 使用 HRNet 提取动物骨架关键点
3. 🧠 **行为识别**: 使用 ST-GCN 进行多帧骨架时序分析，识别行为类别

## 🎬 Demo

![Demo](test2.gif)

## 📋 支持的行为类别

- 🐖 **Stand** - 站立
- 🚶 **Walk** - 行走  
- 🏃 **Run** - 奔跑
- 😴 **Lay** - 躺卧
- 🍽️ **Eat** - 进食

## 📦 安装配置

### 1. 环境依赖

```bash
# 推荐使用 Anaconda/Miniconda
conda create -n animal_action python=3.8
conda activate animal_action

# 安装 PyTorch (根据 CUDA 版本选择)
pip install torch==1.7.0+cu110 torchvision==0.8.0+cu110 torchaudio==0.7.0 -f https://download.pytorch.org/whl/torch_stable.html

# 安装其他依赖
pip install -r requirements.txt
```

### 2. YOLOX 配置

详细配置说明请参考：[YOLOX Official](https://github.com/Megvii-BaseDetection/YOLOX)

克隆 YOLOX 到项目目录：
```bash
cd yolox
git clone https://github.com/Megvii-BaseDetection/YOLOX.git
pip install -e .
```

## 📥 预训练模型下载

### 目标检测模型 (YOLOX-S)

| 描述 | 百度网盘链接 | 提取码 |
|------|-------------|--------|
| **动物检测** | [下载](https://pan.baidu.com/s/13xstEeDE0Eh9CsikGETYLQ) | gvn7 |
| **骨架关键点检测** | [下载](https://pan.baidu.com/s/10CWV0Qrbn69XXRjygnSdbA) | nwtr |
| **行为识别模型** | [下载](https://pan.baidu.com/s/188_0wvfiKCQKOCYshb-58g) | 5ai5 |

> 💡 百度网盘链接有效期有限，如遇失效请通知维护者更新。

## 🚀 使用指南

### 1. 视频行为识别 (推荐)

```bash
# 基本用法
python tools/top_down_video_det.py \
    -n yolox-s \
    --path <视频路径> \
    -c <YOLOX 权重路径> \
    -pose <骨架检测权重路径> \
    --save_result \
    --device gpu
```

**参数说明：**
- `-n`: YOLOX 模型类型 (yolox-s / yolox-l)
- `--path`: 输入视频文件路径
- `-c`: YOLOX-S 预训练权重路径
- `-pose`: HRNet 骨架检测权重路径
- `--save_result`: 保存识别结果视频和图像

**示例：**
```bash
python tools/top_down_video_det.py \
    -n yolox-s \
    --path data/test_video.mp4 \
    -c checkpoints/yolox_s.pth \
    -pose checkpoints/hrnet_w32_ap10k_256_256.pth \
    --save_result \
    --device gpu
```

### 2. 训练骨架行为识别模型

```bash
cd Actionsrecognition
python train.py
```

**训练参数：**
- 默认配置文件位于 `exps/default/` 目录
- 可自定义修改网络结构和超参数
- 训练日志保存在 `YOLOX_outputs/` 目录

## 🏗️ 项目结构

```
Animal_Action/
├── Actionsrecognition/      # ST-GCN 行为识别模块
│   ├── Models.py           # 模型定义
│   ├── Utils.py            # 工具函数
│   └── train.py            # 训练脚本
├── Track/                   # 跟踪模块
│   ├── Tracker.cpython-38.pyc
│   └── iou_matching.py     # IOU 匹配算法
├── exps/                    # YOLOX 实验配置
├── mmpose/                  # MMPose 姿态估计框架
├── pose/                    # HRNet 骨架检测
├── tools/                   # 工具脚本
│   └── top_down_video_det.py  # 视频检测主程序
├── yolox/                   # YOLOX 目标检测
├── ckpt/                    # 预训练模型权重 (不提交到 git)
├── YOLOX_outputs/           # 训练输出 (不提交到 git)
├── README.md                # 本文档
└── requirements.txt         # Python 依赖列表
```

## 🔬 技术架构

### Pipeline 流程

```mermaid
graph LR
    A[输入视频] --> B[YOLOX 检测]
    B --> C{动物区域提取}
    C --> D[HRNet 骨架估计]
    D --> E[ST-GCN 时序分析]
    E --> F[行为分类结果]
```

### 核心组件

1. **YOLOX-S** (目标检测)
   - 单阶段目标检测器
   - mAP: ~50% on COCO
   - 速度：~70 FPS on T4 GPU

2. **HRNet-W32** (姿态估计)
   - 高分辨率网络架构
   - AP10K 数据集预训练
   - 精度：90+ AP on AP10K

3. **ST-GCN** (行为识别)
   - 时空图卷积网络
   - 支持多帧时序建模
   - 基于骨架的运动特征提取

## 📊 性能指标

| 任务 | 指标 | 数值 |
|------|------|------|
| 目标检测 | mAP@0.5 | ~85% |
| 姿态估计 | AP (Skeleton) | ~92% |
| 行为识别 | Accuracy | ~88% |

## 🛠️ 常见问题

### Q1: CUDA out of memory?

**解决方案：**
- 减小 batch size
- 降低输入分辨率
- 使用更大显存的 GPU

### Q2: 检测不到动物？

**检查项：**
- 确认 YOLOX 权重已正确下载
- 检查视频质量（光照、清晰度）
- 调整检测阈值参数

### Q3: 行为识别准确率不高？

**建议：**
- 增加训练数据量
- 延长 ST-GCN 时序窗口
- 微调预训练模型

## 📚 引用参考

本项目基于以下开源项目构建：

| 项目 | 链接 |
|------|------|
| **YOLOX** | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| **AP-10K** | [AlexTheBad/AP-10K](https://github.com/AlexTheBad/AP-10K) |
| **ST-GCN** | [yysijie/st-gcn](https://github.com/yysijie/st-gcn) |
| **Human Falling Detect** | [GajuuzZ/Human-Falling-Detect-Tracks](https://github.com/GajuuzZ/Human-Falling-Detect-Tracks) |

## 📄 许可证

本项目仅供学术研究和教育用途。如需商业用途，请联系维护者获取授权。

## 👥 贡献指南

欢迎提交 Issue 和 Pull Request！在开始之前：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启 Pull Request

## 📧 联系方式

如有问题，请通过 GitHub Issues 联系。

---

**Made with ❤️ by DeepLabc Team**
