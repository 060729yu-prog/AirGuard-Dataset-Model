# AirGuard · 数据集与模型

> **城市呼吸健康风险预警平台** —— 数据集与训练好的模型公开存档  
> GitHub：<https://github.com/060729yu-prog/AirGuard-Dataset-Model>

本仓库是 AirGuard 项目（人工智能基础课程作品）配套的**数据集与模型**，与《算法文档》中的方法、实验口径一致。  
仓库顶层只保留两个目录：`dataset/` 存放数据，`model/` 存放训练好的参数、评估指标与运行环境说明。

---

## 目录结构

```text
AirGuard-Dataset-Model/
├── README.md                         本文件
├── CHECKSUMS.sha256                  全仓库文件 SHA-256 清单
├── dataset/                          数据集
│   ├── README.md                     数据来源、字段、预处理与划分
│   ├── raw/                          原始数据格式样本（30 天国控站 CSV + 5 城气象 JSON）
│   └── processed/
│       ├── panel.csv.gz              全量小时面板：639,265 行 × 25 列
│       ├── observations.csv.gz       后端入库子集：120,351 行 × 20 列
│       ├── feature_spec.json         32 通道顺序、均值/方差、目标、划分、模型配置
│       ├── router_samples.csv         一句话上报 6 类语料 2,544 条
│       └── router_natural_test.csv    未参与训练的手写口语句 48 条
└── model/                            模型
    ├── README.md                     权重清单、模型输入输出与指标
    ├── ENVIRONMENT.md                运行环境配置说明（训练 / 推理）
    ├── requirements.txt              Python 训练、评估依赖
    ├── weights/                      训练好的参数
    │   ├── patchtst_final.pt         PatchTST-AQ PyTorch state_dict（612,144 参数）
    │   ├── airguard_patchtst.onnx    部署用 ONNX（2.53 MB，内嵌预处理与残差）
    │   ├── exceed_lr.json            超标概率逻辑回归参数（75 / 35 两档）
    │   ├── weather_lr.json           天气要素 Ridge 多输出回归参数
    │   ├── router.json               文本分类 TF-IDF + 逻辑回归参数
    │   ├── feature_spec.json         模型输入规范
    │   └── SHA256SUMS.txt            权重文件校验和
    └── metrics/                      评估指标与实验图表
        ├── metrics.json / calibration.json / ablation.json / ensemble.json
        ├── segments.json / practical.json / exceed_lr.json / weather_metrics.json
        ├── router_metrics.json
        └── figures/                  实验图（PNG）
```

> 说明：逐样本预测归档 `preds.npz` 约 34.7 MB，超过 GitHub 网页端单文件 25 MB 上传限制，因此未放入本仓库；它仍保留在原课程提交包 `04_数据集与模型/experiments/` 中。本仓库保留全部指标 JSON 与实验图表。

---

## 数据集速览

- **任务**：用过去 72 小时的空气与气象观测，预测未来 24 小时逐时 PM2.5 与 O₃ 浓度。
- **空间范围**：41 个城市，覆盖京津冀、长三角、珠三角、成渝、汾渭平原等区域。
- **时间范围**：2025-01-01 至 2026-12-12（实际获取 709 个国控站日文件）。
- **全量面板**：`dataset/processed/panel.csv.gz`，**639,265 行 × 25 列**，逐小时。
- **数据来源**：公开国控站逐时空气质量（quotsoft 同步） + Open-Meteo ERA5 气象再分析数据。
- **模型输入**：过去 **72 小时 × 32 通道**；**输出**：未来 **24 小时 × 2 目标**（PM2.5、O₃），单次前向输出 48 个值。
- **时间划分**：训练 2025-01-01～2026-03-31；验证 2026-04-01～2026-06-30；测试 2026-07-01～2026-12-12；切分边界留 96 h 隔离带。

> `dataset/raw/` 是为了减小仓库体积而保留的原始格式样本：30 个国控站日 CSV、5 个城市 Open-Meteo 原始 JSON 和 `cities.txt`。全量建模数据保存在 `dataset/processed/`。详细字段和清洗规则见 [dataset/README.md](dataset/README.md)。

---

## 模型速览

| 编号 | 任务 | 方法 | 训练好的参数 | 测试表现 |
|---|---|---|---|---|
| **M1** | 未来 24h 逐时 PM2.5 / O₃ 浓度 | **PatchTST-AQ**：72×32 → 11 个 patch → 2 层 4 头 Transformer → 24×2 | `model/weights/patchtst_final.pt`（PyTorch state_dict）、`model/weights/airguard_patchtst.onnx`（部署） | 24h PM2.5 MAE **10.14 μg/m³**、R² **0.397**；标定后预警 F1 **0.6529** |
| **M2** | 明天 PM2.5 超标概率（≥75 / ≥35 μg/m³） | 逻辑回归（7 个当日指标，两档各一个模型） | `model/weights/exceed_lr.json` | AUC **0.9437 / 0.9093** |
| **M3** | 未来 24h 气温、湿度、风速、降水、云量 | Ridge 多输出回归（15 个特征 → 5 项 × 24h） | `model/weights/weather_lr.json` | 气温 MAE **2.70℃**（持续性基线 3.24℃） |
| **M4** | 一句话反映空气问题，6 类文本分类 | 字符 1–3 gram TF-IDF + 多分类逻辑回归 | `model/weights/router.json` | 未见手写句 **47/48 = 97.9%** |

另外，AI 小助手的 kNN 相似日和遮挡归因属于**无参数模块**；AQI、运动/开窗窗口、吸入量和阈值提醒属于**规则层**，不是训练得到的模型。

主模型关键信息：

- PatchTST-AQ 按 2023 ICLR PatchTST 论文思路，用 **PyTorch 从零编写**，随机初始化、本机 16 线程 CPU 训练 14 轮（约 30 分钟），**无预训练权重、无外部大模型 API**；
- 结构：`patch_len=12`、`stride=6` → 11 个 patch；`d_model=96`、2 层、4 头、`d_ff=192`、dropout 0.08；总参数 **612,144**；
- ONNX 输入 `window: float32[1,72,32]` 为**原始物理量**，输出 `forecast: float32[1,24,2]`；输入归一化、持久性残差、输出反标准化已内嵌在计算图中；
- 部署实测：Java 端 ONNX Runtime 单次推理约 **0.4 ms**，与 PyTorch 最大输出偏差 **2.7×10⁻⁵**。

权重文件、加载方式与指标说明见 [model/README.md](model/README.md)；环境与安装步骤见 [model/ENVIRONMENT.md](model/ENVIRONMENT.md)。

---

## 快速开始

### 1. 训练 / 评估环境（Python，CPU）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r model/requirements.txt
```

已验证：Windows 11 x64、16 线程 CPU、32 GB 内存（无 GPU）、Python 3.13 + PyTorch 2.x CPU。  
轻量推理/部署端：JDK 1.8+、ONNX Runtime 1.16.3（Java 绑定）。

### 2. 使用 ONNX 模型推理

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("model/weights/airguard_patchtst.onnx",
                            providers=["CPUExecutionProvider"])
# 原始物理量：1 个城市、过去 72 小时、32 个通道
window = np.zeros((1, 72, 32), dtype=np.float32)
forecast = sess.run(None, {"window": window})[0]   # shape: (1, 24, 2)
# forecast[0, :, 0] = 未来 24h PM2.5；forecast[0, :, 1] = 未来 24h O3
```

> 输入通道顺序、标准化统计量必须以 `model/weights/feature_spec.json` 为准。归一化/反标准化已经包含在 ONNX 图里，不要再手工标准化。

---

## 可复现性与校验

- 评估指标原始文件与实验图在 `model/metrics/`；逐样本预测 `preds.npz`（约 34.7 MB，超过网页单文件上传上限）保留在原课程提交包中。
- `CHECKSUMS.sha256` 记录本仓库所有发布文件（除自身）的 SHA-256，可用 `sha256sum -c CHECKSUMS.sha256` 校验（Windows PowerShell 可参考下方片段）。
- 训练细节、损失函数、对照实验（6 个模型）与 4 组消融见《算法文档》和原项目提交包。

```powershell
Get-Content CHECKSUMS.sha256 | ForEach-Object {
  $hash, $path = $_ -split '  ', 2
  if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLower() -ne $hash) { Write-Host "MISMATCH $path" }
}
```

---

## 使用声明

- 空气质量原始数据来自中国环境监测总站全国城市空气质量实时发布平台公开归档；气象数据来自 Open-Meteo Historical Weather API（ERA5，CC BY 4.0）。仅用于课程教学与科研分析，原数据版权归原发布方所有。
- 模型预测存在误差，尤其对重污染峰值可能低估；项目输出只作生活参考，不能替代官方空气质量发布或医疗建议。
- 与本文方法和结果对应的说明文档为提交包中的《算法文档》（`05_系统文档/算法文档.docx`）。
