# 运行环境配置说明

本文件说明复现 AirGuard 模型训练/评估以及加载已训练权重推理所需的软硬件环境。配套依赖清单见 [`requirements.txt`](requirements.txt)。

## 1. 实测训练环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 x64 |
| CPU / 内存 | 16 线程 CPU / 32 GB 内存，**无 GPU** |
| 训练语言 / 框架 | Python 3.13，PyTorch 2.x（CPU），NumPy、Pandas、scikit-learn |
| 辅助包 | onnx、onnxruntime、matplotlib（导出 ONNX、评估与绘图） |
| 主模型训练耗时 | 单轮约 2 分钟，14 轮约 **30 分钟**（16 线程 CPU） |
| 轻量模型训练耗时 | 超标概率 / 天气要素 / 文本分类各约 5–20 秒 |
| 随机种子 | 2026（Python、NumPy、PyTorch 同步固定） |

> 训练不需要显卡；`pip install torch` 安装任意 2.x CPU 版本即可。Python 3.10+ 可用，本项目实际验证使用 Python 3.13。

## 2. 安装训练 / 评估依赖（Python）

推荐在虚拟环境中安装：

```powershell
cd AirGuard-Dataset-Model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r model\requirements.txt
```

Linux / macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r model/requirements.txt
```

`model/requirements.txt` 中列出：

```text
numpy>=1.26
pandas>=2.0
scikit-learn>=1.3
torch>=2.0
onnx>=1.15
onnxruntime>=1.16
matplotlib>=3.8
```

验证安装：

```bash
python -c "import torch, numpy, pandas, sklearn, onnx, onnxruntime, matplotlib; print(torch.__version__, onnxruntime.__version__)"
```

## 3. 部署 / 推理运行环境（Java）

| 组件 | 版本 / 配置 |
|---|---|
| JDK | 1.8+（已在 JDK 1.8 验证） |
| Web 框架 | Spring Boot 2.7（内嵌 Tomcat）+ MyBatis-Plus |
| 推理引擎 | ONNX Runtime **1.16.3**（Java 绑定，CPUExecutionProvider） |
| 数据库 | H2 文件模式（无需 MySQL） |
| 推理模型 | `weights/airguard_patchtst.onnx`（2.53 MB，输入 `window[1,72,32]` → 输出 `forecast[1,24,2]`） |
| 其他模型 | `exceed_lr.json`、`weather_lr.json`、`router.json` —— Java 端直接加载 JSON 参数推理 |
| 单次推理耗时 | 约 **0.4 ms**（首次调用含图加载 31–34 ms） |

部署端不需要 Python；模型权重与推理库随 Java 后端打包，可离线运行。ONNX 与 PyTorch 最大输出偏差 2.7×10⁻⁵。

## 4. 输入 / 输出含义

- 输入 `window`：单样本 `float32[1,72,32]`，过去 72 小时 × 32 个通道，顺序见 `weights/feature_spec.json` 的 `channels` 字段；
- 输出 `forecast`：`float32[1,24,2]`，第 1 维是未来 1–24 小时，第 2 维 0=PM2.5（μg/m³）、1=O₃（μg/m³）；
- 输入是**原始物理量**；z-score 标准化（训练段均值/标准差）、持久性残差与输出反标准化已内嵌于 ONNX 图，无需也不应外部重复标准化。

## 5. 主模型训练参数（复现参考）

| 参数 | 值 |
|---|---|
| 输入 / 输出 | 72×32 → 24×2（PM2.5、O₃） |
| Patch / stride | patch_len=12，stride=6 → 11 个 patch |
| 模型宽度 | d_model=96，2 层，4 头，d_ff=192，dropout=0.08 |
| 参数量 | 612,144 |
| 优化器 / 学习率 | AdamW，weight decay=1e-4，最大学习率 1e-3 |
| 调度 | OneCycleLR，pct_start=0.2 |
| 批大小 / 训练轮次 | 512 / 14 轮（第 8 轮 EMA 验证最优） |
| 损失 | 长程加权 Huber：β=20，24 步权重 0.55→1.75 线性递增 |
| EMA | 自第 4 轮起，decay=0.998 |
| 梯度裁剪 | L2 范数 ≤ 1.0 |
| 最佳选模 | 验证集 24 小时平均 MAE 最小；最终为第 8 轮 EMA 权重 |

## 6. 轻量模型环境

- **M2 超标概率**：scikit-learn `LogisticRegression`，两项二分类（75 / 35 μg/m³），L2 正则，`max_iter=2000`；
- **M3 天气要素**：scikit-learn `Ridge(alpha=1.0)` 多输出回归，15 个特征 → 120 个输出；
- **M4 文本分类**：`TfidfVectorizer(char 1–3 gram, min_df=2, max_features=30000, sublinear_tf)` + `LogisticRegression(C=4.0, max_iter=2000)`。

三个轻量模型均用同一份 41 城面板数据/文本语料训练，随机种子固定 2026；Python 依赖同样包含在 `requirements.txt` 中。

## 7. 常见问题

| 问题 | 说明 |
|---|---|
| 没有 GPU 可以训练吗？ | 可以。主模型仅 61 万参数，16 线程 CPU 约 30 分钟；无需安装 CUDA。 |
| 可以直接用 `patchtst_final.pt` 推理吗？ | `state_dict` 用于继续训练/迁移；部署推理建议使用 `airguard_patchtst.onnx`，它已包含完整预处理与反标准化。 |
| 是否需要 Java 运行整个 Web 系统？ | 是；但只做离线分析/复算指标时只需要 Python 环境 + 本仓库的数据与指标即可。 |
| 指标结果从哪里核对？ | `model/metrics/metrics.json`、`calibration.json`、`ablation.json` 等原始 JSON 与 `figures/` 图表。 |
