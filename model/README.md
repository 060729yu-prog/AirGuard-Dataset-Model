# AirGuard 模型

本目录存放 AirGuard 训练好的全部模型参数、评估指标与运行环境配置说明，对应《算法文档》第 3–5 章。

## 1. 权重文件（`weights/`）

| 文件 | 大小 | 类型 / 输入输出 | 对应模型 |
|---|---:|---|---|
| `weights/patchtst_final.pt` | 2.35 MiB | PyTorch `state_dict`，612,144 个可训练参数 | M1 PatchTST-AQ 最终训练权重（第 8 轮 EMA 最优） |
| `weights/airguard_patchtst.onnx` | 2.53 MiB | ONNX IR v9，单文件内联权重；输入 `window: float32[1,72,32]`（原始物理量）→ 输出 `forecast: float32[1,24,2]` | M1 部署模型，含内置 z-score、持久性残差、反标准化 |
| `weights/exceed_lr.json` | 2.6 KB | 7 个特征均值/标准差 + 两档逻辑回归权重 | M2 超标概率（75 / 35 μg/m³） |
| `weights/weather_lr.json` | 16 KB | 15 个特征标准化参数 + 5 项天气要素 × 24 步 Ridge 权重 | M3 天气要素模型 |
| `weights/router.json` | 524 KB | 字符 1–3 gram TF-IDF 词表/IDF + 6 类逻辑回归权重 | M4 一句话文本分类 |
| `weights/feature_spec.json` | 4 KB | 32 通道顺序、训练段均值/方差、目标通道、划分区间、模型配置 | 主模型输入规范 |

> `patchtst_final.pt` 和其余权重**均为本项目自写自训**：没有加载预训练权重，也没有调用外部大模型接口。

### M1 主模型结构（PatchTST-AQ）

- 输入：`[B, 72, 32]`，32 通道 = 6 污染物 + 12 气象 + 6 时间编码 + 3 历史统计 + 2 邻域传输 + 3 城市属性；
- Patch：`patch_len=12`、`stride=6` → 11 个 patch，每个 patch `12×32=384` 维，线性投影到 `d_model=96` + 可学习位置编码；
- 编码器：2 层、4 头 Transformer，`d_ff=192`、Pre-LN、GELU、dropout 0.08，通道联合投影；
- 输出：展平 `11×96=1056` → MLP `1056→384→48` → reshape `24×2`，一次前向输出未来 24 小时 PM2.5 与 O₃ 共 48 个值；
- 三处针对性改造：**持久性残差**、**标准化烘焙进 ONNX 计算图**、**长程加权 Huber（β=20，权重 0.55→1.75）**；
- 训练：PyTorch 自写、随机初始化；16 线程 CPU、14 轮约 30 分钟、AdamW + OneCycle、batch 512、EMA 0.998（第 4 轮起）、按验证集 24h MAE 选到第 8 轮；
- 训练/验证/测试：133,779 / 13,078 / 48,942 个窗口，时间切分 + 96 h purge；标准化统计量只来自训练段。

### 轻量模型

| 模型 | 输入 → 输出 | 训练方式 | 测试结果 |
|---|---|---|---|
| M2 超标概率 | 7 个当日指标（当前 PM2.5、过去 24h PM2.5 均值、当前 O₃、风速、边界层高度、湿度、气温）→ 75 / 35 μg/m³ 两档超标概率 | scikit-learn 逻辑回归，L2 正则，`max_iter=2000` | AUC **0.9437 / 0.9093**；输出 Top-3 贡献因素 |
| M3 天气要素 | 15 个当天特征 → 气温、湿度、风速、降水、云量（5×24=120 个输出） | scikit-learn Ridge，`alpha=1.0` | 气温 MAE **2.70℃**（持续性基线 3.24℃），湿度 12.46%，风速 3.39 m/s |
| M4 文本分类 | 一句话文本 → 餐饮油烟 / 施工扬尘 / 焚烧冒烟 / 机动车尾气 / 工业废气 / 咨询建议 6 类概率 | 字符 1–3 gram TF-IDF（`min_df=2, max_features=30000, sublinear_tf`）+ 逻辑回归（`C=4.0`） | 未见手写句 **47/48 = 97.9%**；模板测试 100% |

## 2. 评估指标与实验产物（`metrics/`）

| 文件 | 内容 |
|---|---|
| `metrics.json` | 六模型（Persistence / SeasonalNaive / Ridge / GBDT / LSTM-AQ / PatchTST-AQ）在各预测步长上的 MAE/RMSE/R² 与业务指标、训练曲线 |
| `calibration.json` | 预警阈值标定结果（最优阈值 τ=59，标定后 F1 0.6529） |
| `ablation.json` / `ablation_v1_zero_mask.json` | 通道消融 v2（均值填充）与 v1（置零） |
| `ensemble.json` | 验证集融合权重搜索（0.25×PatchTST + 0.75×LSTM → MAE 9.81，但预警 F1 下降，未部署） |
| `segments.json` | 分城市 / 季节 / 污染等级误差 |
| `practical.json` | 应用侧评测：分时段误差、2h 运动窗口、吸入量、开窗、75/35 阈值 |
| `exceed_lr.json` | 超标概率逻辑回归参数与指标（与 `weights/exceed_lr.json` 同源） |
| `weather_metrics.json` | 天气要素 Ridge 指标 |
| `router_metrics.json` | 文本分类指标与配置 |
| `figures/` | 13 张实验图（PNG，200 dpi） |

主结果：24h PM2.5 **MAE 10.14 μg/m³**、RMSE 15.95、**R² 0.397**；固定阈值 F1 0.5558，阈值标定后 **F1 0.6529（P 0.691 / R 0.619）**。  
部署一致性：PyTorch ↔ ONNX 最大输出偏差 **2.7×10⁻⁵**；Java ONNX Runtime 单次推理约 **0.4 ms**（首次含图加载 31–34 ms）。  
已知局限：24h 长期误差和峰值低估明显（严重污染仅 6 个测试窗口，MAE 226），预测只作趋势参考与生活建议，不替代官方发布或医疗意见。

> 逐样本预测归档 `preds.npz`（约 34.7 MB）超过 GitHub 网页端单文件 25 MB 上限，保留在原课程提交包中；本仓库已包含全部评估指标 JSON、图表与模型权重。

## 3. 推理接口（ONNX）

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("weights/airguard_patchtst.onnx",
                            providers=["CPUExecutionProvider"])
window = np.zeros((1, 72, 32), dtype=np.float32)   # 原始物理量；通道顺序见 feature_spec.json
forecast = sess.run(None, {"window": window})[0]   # (1, 24, 2)
# forecast[0, :, 0] == PM2.5 未来 24h；forecast[0, :, 1] == O3 未来 24h
```

**注意**：`airguard_patchtst.onnx` 已把训练段 z-score、持久性残差与反标准化烘焙进计算图，输入必须是**原始物理量**，不要在外面再做标准化。

## 4. 运行环境

详见 [`ENVIRONMENT.md`](ENVIRONMENT.md) 与 [`requirements.txt`](requirements.txt)。  
摘要：训练/评估用 Python 3.10+（实测 Python 3.13）+ PyTorch 2.x CPU + NumPy/Pandas/scikit-learn/onnx/onnxruntime/matplotlib；推理部署用 JDK 1.8+、ONNX Runtime 1.16.3（Java 绑定）。无需 GPU，不需要 Python 常驻。

## 5. 证据说明

- 源码（原项目提交包内）：`03_项目源码/ai/airguard_ai/models.py` 定义 `PatchTSTAQ`、`NormalizedForecaster`；`final_model.py` 定义长程加权 Huber、EMA、OneCycle 与训练循环；
- 主模型重训命令：`python -m airguard_ai.final_model --panel panel.csv --out results --epochs 14`；
- 轻量模型：`train_exceed.py`、`train_weather.py`、`train_text_router.py` 均可由 `dataset/processed/panel.csv.gz` 与文本语料重训（各几秒）；
- 全部权重、指标与原始数据均在本仓库，`../CHECKSUMS.sha256` 可校验完整性。
