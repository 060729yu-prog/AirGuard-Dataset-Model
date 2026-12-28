# AirGuard 数据集

本目录存放 AirGuard 的原始数据样本与预处理后的全量数据集，对应《算法文档》第 2 章“数据与特征”。

## 1. 数据来源

### 1.1 国控站空气质量小时数据

| 项目 | 内容 |
|---|---|
| 发布方 | 中国环境监测总站「全国城市空气质量实时发布平台」 |
| 获取渠道 | 公开归档镜像 `https://quotsoft.net/air/data/china_cities_YYYYMMDD.csv`（quotsoft 同步） |
| 污染物 | PM2.5、PM10、SO₂、NO₂、O₃、CO 六项浓度 + AQI |
| 覆盖 | 41 个城市，2025-01-01 至 2026-12-12（实际获取 709 个日文件） |
| 单位 | 颗粒物/气态污染物 μg/m³；CO mg/m³ |
| 用途 | 政府公开环境监测数据，仅用于课程教学与科研分析 |

原始日文件全量约 259 MB。本仓库 `raw/AQI样本_30天/` 保留最近 30 个日文件（2026-11-13～2026-12-12）作为格式样本；完整建模数据已包含在下方的 `processed/panel.csv.gz` 中。

### 1.2 ERA5 气象再分析数据

| 项目 | 内容 |
|---|---|
| 数据源 | Open-Meteo Historical Weather API（底层 ECMWF ERA5 再分析） |
| 接口 | `https://archive-api.open-meteo.com/v1/archive` |
| 变量 | 2 m 气温、相对湿度、露点、地面气压、小时降水、总云量、10 m 风速、10 m 风向、短波辐射、大气边界层高度、VPD（11 项） |
| 分辨率 | 逐小时，时区 Asia/Shanghai，与国控站整点对齐 |
| 许可 | CC BY 4.0（非商业免费） |

`raw/气象样本_5城/` 保留北京、天津、石家庄、上海、广州 5 个城市原始 JSON 作为样本；全量 41 城数据已融合进 `processed/panel.csv.gz`。

### 1.3 城市属性

经纬度、海拔来自 Open-Meteo 返回的格点坐标与 DEM 高程（`raw/cities.txt`）；人口及敏感人群占比为公开统计公报与报告口径整理，用于系统侧风险提示，不进入主模型输入（主模型只使用经纬度、海拔三项静态特征）。

## 2. 文件清单

| 路径 | 内容 | 规模 |
|---|---|---|
| `raw/AQI样本_30天/*.csv` | 30 个国控站原始逐日宽表样本 | 约 11.7 MB |
| `raw/气象样本_5城/*.json` | 5 个城市 Open-Meteo 原始逐时 JSON 样本 | 约 6 MB |
| `raw/cities.txt` | 41 城中英文名、经纬度 | 1 KB |
| `processed/panel.csv.gz` | **全量小时面板数据**（41 城 × 709 天，逐小时） | **639,265 行 × 25 列**，约 23.7 MiB（level-9 gzip；解压后与原始面板逐字节一致） |
| `processed/observations.csv.gz` | 后端入库子集（面板后 120 天切片） | 120,351 行 × 20 列，3.34 MiB |
| `processed/feature_spec.json` | 32 通道顺序、训练段均值/标准差、目标、时间划分、模型配置 | 4 KB |
| `processed/router_samples.csv` | 一句话上报文本分类语料 | 2,544 行（text,label） |
| `processed/router_natural_test.csv` | 未参与训练的手写口语测试句 | 48 行（text,label） |
| `SHA256SUMS.txt` | 数据集文件 SHA-256 校验和 | — |

## 3. `processed/panel.csv.gz` 字段（25 列）

| 字段 | 含义 | 单位 |
|---|---|---|
| `city`, `time` | 城市代码（拼音）、整点观测时刻 | — |
| `aqi` | 国控站发布 AQI | — |
| `pm25`, `pm10`, `so2`, `no2`, `o3` | 五项污染物小时浓度 | μg/m³ |
| `co` | 一氧化碳小时浓度 | mg/m³ |
| `temp`, `dew` | 气温、露点 | ℃ |
| `rh` | 相对湿度 | % |
| `pres` | 地面气压 | hPa |
| `precip` | 小时降水量 | mm |
| `cloud` | 总云量 | % |
| `ws`, `wd` | 10 m 风速、风向 | m/s、° |
| `srad` | 短波辐射 | W/m² |
| `blh` | 大气边界层高度 | m |
| `vpd` | 饱和水汽压差 | kPa |
| `lat`, `lon`, `elev` | 城市纬度、经度、海拔 | °、°、m |
| `nbr_pm25`, `nbr_o3` | 最近 6 个邻城按反距离加权的 PM2.5 / O₃ | μg/m³ |

`observations.csv.gz` 字段为 `code, ts, pm25, pm10, so2, no2, o3, co, aqi, temp, rh, dew, pres, precip, cloud, ws, wd, srad, blh, vpd`（后端入库版，邻域与静态特征在推理时由后端计算）。

## 4. 32 个模型输入通道（顺序以 `feature_spec.json` 为准）

| 组 | 数量 | 通道 |
|---|---|---|
| 污染物 | 6 | `pm25, pm10, so2, no2, o3, co` |
| 气象 | 12 | `temp, rh, dew, pres, precip, cloud, ws, wd_sin, wd_cos, srad, blh, vpd` |
| 时间编码 | 6 | `hour_sin/cos, dow_sin/cos, doy_sin/cos` |
| 历史统计 | 3 | `pm25_ma24, pm25_max24, pm25_trend24` |
| 区域传输 | 2 | `nbr_pm25, nbr_o3`（最近 6 邻城反距离加权） |
| 城市属性 | 3 | `lat, lon, elev` |

输入张量 `[batch, 72, 32]`（过去 72 小时），输出 `[batch, 24, 2]`（未来 1–24 小时的 PM2.5、O₃）。

## 5. 预处理与时间划分

1. 污染物异常值剔除（浓度 < 0 或 > 5000 μg/m³ 视为缺测，CO > 100 mg/m³、RH 超出 [0,100] 同样处理）；
2. 按城市在时间轴线性插值，最多连续 6 小时；24 h 滚动统计要求整窗齐全；
3. 空气质量与气象按「城市 + 整点」内连接；ERA5 原始 UTC 统一为北京时间；
4. **严格按时间切分**，每个样本的 72 h 输入 + 24 h 输出必须完整落在同一区间，区间之间留 **96 h purge 隔离带**；
5. 标准化均值/标准差**只在训练段统计**，保存在 `feature_spec.json` 中并烘焙进 ONNX 图。

| 划分 | 时间范围 | 可用窗口数 | 采样步长 |
|---|---|---|---|
| 训练集 | 2025-01-01 ～ 2026-03-31 | 133,779 | 3 h |
| 验证集 | 2026-04-01 ～ 2026-06-30 | 13,078 | 6 h |
| 测试集 | 2026-07-01 ～ 2026-12-12 | 48,942 | 3 h |

更详细的列解释、消融与误差分析见原始《算法文档》第 2、5 章以及 `../model/metrics/`。

## 6. 引用与声明

- 中国环境监测总站全国城市空气质量实时发布平台（quotsoft 公开归档镜像）；
- Open-Meteo Historical Weather API / ECMWF ERA5（CC BY 4.0）；
- 数据仅用于课程教学与科研分析，不用于商业用途；预测结果不作为官方空气质量发布或医疗建议。
