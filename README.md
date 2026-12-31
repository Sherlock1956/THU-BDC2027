# THU-BDC2027 Baseline

第十二届（2027 年）"中国高校计算机大赛——大数据挑战赛"官方基准代码。

本项目面向 **A 股日线数据**的**多股票收益预测与组合构建**任务：
- **输入**：截至决策日 T 的 A 股历史日线（Tushare 格式，含后复权收盘价 `adjclose`）；
- **模型**：`LightGBM` 回归模型，以**超额收益**为训练标签，融合 158 个 Alpha 因子、技术指标与 8 个超跌反转因子；
- **输出**：对决策日 T 的全部候选股票打分排序，选出 **Top2** 股票等权配置（各 0.5），写入 `output/result.csv`。

---

## 1. 赛题口径（与 2026 年的差异）

| 维度 | 2026 | 2027 |
|---|---|---|
| 股票范围 | 沪深 300 成分股 | **A 股**（以官方下发数据为准） |
| 官方数据 | 不提供，选手自备（baostock） | **官方统一提供 Tushare 日线**（2023-03-01 起） |
| 预测目标 | 未来一周 | **未来 5 个交易日**：T+1 开盘买入、T+5 开盘卖出 |
| 输出 | `result.csv`（≤5 只，权重和 ≤1） | 同左，且**股票与权重必须由模型预测产生，不可手动设置** |
| 评测方式 | 单一窗口 | **A 阶段单点初筛** + **B 阶段 20 个评测点**（历史随机 10 点 + 未来 10 点） |
| 排名指标 | 单点总收益率 | **NAV = ∏(1+R_k)**，NAV 相同时按 **Score = Mean(R)/Std(R)** |
| 官方重训数据 | 不限 | **2023-03-01 ~ 2026-06-01** |

> 说明：B 阶段由组委会使用截至 2026-06-01 的数据重新训练选手模型，再在横跨 2026-06-02 ~ 2027-06-04 的 20 个决策日上推理。因此本 baseline **不写死任何训练或预测日期**：训练窗口随输入数据最后一个交易日自动滚动，推理默认取输入数据的最后一个交易日作为决策日 T。

---

## 2. 环境配置

- Python 3.12（`requires-python >=3.10,<3.13`）
- 依赖见 `pyproject.toml` 与 `uv.lock`：`lightgbm`、`numpy`、`pandas`、`ta-lib`（≥0.8 的 wheel 已内置 C 库，无需单独编译 TA-Lib）
- 本地用 Tushare 拉数时额外安装：`uv sync --extra data`

Baseline 基于 LightGBM，在 CPU 上训练即可，**无需 GPU**；在 RTX 3090 服务器上训练和推理均可在数分钟内完成，且固定随机种子后可逐字节复现。

```bash
uv sync --frozen
source .venv/bin/activate
```

---

## 3. 数据

### 3.1 官方数据格式

数据放在挂载目录 `data/` 下，CSV（UTF-8）字段如下：

| 字段 | 含义 |
|---|---|
| `tradedate` | 交易日期（`YYYYMMDD` 或 `YYYY-MM-DD`） |
| `symbol` | 股票代码（如 `000001.SZ`、`600000.SH`） |
| `high` / `low` / `open` / `close` | 未复权最高/最低/开盘/收盘价 |
| `adjclose` | **后复权**收盘价 |
| `volume` | 成交量（手） |
| `amount` | 成交额（千元） |

- 训练默认读取 `data/train.csv`；
- 推理优先读取 `data/test.csv`，若不存在则回退到 `data/train.csv`。

### 3.2 后复权处理（重要）

官方数据只给出后复权**收盘价** `adjclose`，`open/high/low` 为未复权价格。本代码在 `code/src/data_utils.py` 中按复权因子 `factor = adjclose / close` 将 `open/high/low` 与成交均价 `vwap` 一并转换为后复权口径，再计算全部技术因子与 T+1→T+5 开盘价收益标签，避免除权除息日产生虚假跳空。

### 3.3 用 Tushare 自行拉取数据（本地实验）

本代码对股票数量**没有任何限制**：拉数据、训练、推理均按数据中的 `symbol` 动态处理，默认即支持**全 A 股**。

```bash
export TUSHARE_TOKEN="你的token"
# 默认按交易日全市场拉取全 A 股（含期间退市股，请求数少、速度快）
python get_stock_data_tushare.py --start 20230301 --end 20270228 --output data/stock_data.csv
# 如需排除北交所：加 --exclude-bj
# 快速试验可只拉沪深300成分股：加 --index 000300.SH（自动切换为逐股拉取）
```

切分训练/推理数据：

```bash
python data/split_train_test.py --input data/stock_data.csv \
    --train-start 20230301 --train-end 20260601 \
    --test-start 20230301 --test-end 20260814
```

---

## 4. 预训练模型

本 baseline **不使用任何外部预训练模型与外部数据**，仅使用官方提供的量价数据。

---

## 5. 算法

### 5.1 整体思路

把"未来 5 个交易日选哪几只股票"建模为**截面回归问题**：每只股票每天一行特征，预测其未来 5 日**超额收益**（个股收益减去当日全市场均值），每天按预测分排序，选取得分最高的 2 只股票等权持有。

### 5.2 特征（203 维，`code/src/featurework.py`）

全部基于后复权量价计算，严格后视（只用 T 日及以前数据）：

1. **原始量价与衍生列（9 维）**：后复权 `open/high/low/close`、`volume`、`amount`、振幅、涨跌额、涨跌幅；
2. **158 个 Alpha 因子**：K 线形态、价格相对位置、多周期（5/10/20/30/60 日）价格变化、均线、标准差、线性回归斜率/拟合度/残差、区间极值、分位数、时序排名、RSV、极值位置、量价相关性、涨跌天数与幅度占比、成交量统计、量加权波动等；
3. **技术指标（28 维）**：SMA/EMA、MACD、RSI、KDJ、布林带、ATR、OBV、量比、多周期收益与波动率、价差等；
4. **超跌反转因子（8 维）**：10/20/30 日回撤 `dd_*`、10/20 日乖离率 `bias_*`、10/20 日下跌天数占比 `down_days_*`、80 日中期涨幅 `ret_80`。

### 5.3 模型与损失函数

- **模型**：LightGBM 回归（L2 损失），`num_leaves=63`、`learning_rate=0.05`、`feature_fraction=0.8`、`bagging_fraction=0.8`、`bagging_freq=1`，最多 500 轮，早停 50 轮；
- **随机种子**：`seed=42`（CPU 固定线程数下，相同数据与依赖版本的训练结果可逐字节复现）；
- **标签**：`label_i = (open_{i,T+5} / open_{i,T+1} - 1) - mean_j(open_{j,T+5} / open_{j,T+1} - 1)`，剔除大盘涨跌（beta），专注学习截面相对强弱；
- **训练窗口**：以训练数据最后一个交易日为终点，**往前滚动 20 个月**；窗口内最后 40 个交易日作为早停验证集，其余用于训练。最后 5 个交易日因缺少未来行情没有标签，会自动剔除（天然防泄漏）。

### 5.4 选股与仓位分配

- 对决策日 T 的全部候选股票打分，按分数降序取 **Top2**；
- **等权配置**，各 `0.5`（权重合计 `1.0`，不含现金）；
- 不做任何后处理或人工过滤，选股与权重完全由模型分数决定。

### 5.5 数据扩增与模型集成

无数据扩增，无多模型集成（单模型、单种子，保证简洁与可复现）。

---

## 6. 训练流程

```bash
sh train.sh          # 等价于 python code/src/train.py
```

`code/src/train.py` 步骤：
1. 读取 `data/train.csv`，标准化字段并转换为后复权价格；
2. 以数据最后一个交易日为终点，确定最近 20 个月的训练窗口；
3. 多进程逐股票计算 203 维特征；
4. 构建 T+1→T+5 超额收益标签（含标签日历跨度自检）；
5. 划分训练集与尾部 40 个交易日早停验证集，训练 LightGBM；
6. 保存产物到 `model/`：`lgbm_baseline.txt`（模型）、`meta.json`（特征清单与训练元信息）、`feature_importance.csv`（特征重要性）。

---

## 7. 推理流程

```bash
sh test.sh           # 等价于 python code/src/test.py
# 指定历史决策日：python code/src/test.py --date 2026-08-14
```

`code/src/test.py` 步骤：
1. 读取推理数据（优先 `data/test.csv`），加载 `model/lgbm_baseline.txt` 与 `model/meta.json`；
2. 确定决策日 T（默认取数据最后一个交易日），**严格截断到 T 日及以前**；
3. 计算与训练一致的 203 维特征，取 T 日截面对全部候选股票打分；
4. 选 Top2 等权，写入 `output/result.csv`（UTF-8，表头 `stock_id,weight`，股票代码为 6 位数字）。

输出示例（`data/result_example.csv`）：

```csv
stock_id,weight
600372,0.5
600036,0.5
```

---

## 8. Docker 一键运行（标准提交方式）

```bash
# 1) 构建镜像（镜像名固定为 bdc2027）
docker buildx build --platform linux/amd64 -t bdc2027:latest .

# 2) 导出镜像（文件名：队伍名称.tar）
docker save -o 队伍名称.tar bdc2027:latest

# 3) 组委会/本地一键复现：挂载 data/ output/ temp/ 后运行，容器跑完自动退出
docker load -i 队伍名称.tar
docker compose up
```

- `docker-compose.yml` 默认执行 `/app/run.sh`（`init.sh` → `train.sh` → `test.sh`），完成后容器自动退出，结果在 `./output/result.csv`；
- 若仅需用镜像内已有模型对新的评测日推理，可设置环境变量 `BDC_SKIP_TRAIN=1`；
- 使用 GPU 的选手可在 `docker-compose.yml` 中取消 GPU 相关注释（RTX 3090 服务器需已安装 `nvidia-container-toolkit`）。

---

## 9. 本地自测评分

```bash
# 单点收益
python test/score_self.py --pred output/result.csv --data data/stock_data.csv --date 2026-08-14

# 模拟 B 阶段：历史随机 10 点 + 未来 10 点，输出 NAV 与 Score（Mean/Std）
python test/evaluate_b_stage.py --data data/stock_data.csv \
    --hist-start 2025-06-02 --hist-end 2026-05-21 --hist-n 10 \
    --fut-start 2026-05-24 --fut-end 2026-06-04 --fut-n 10 --seed 2027
```

---

## 10. 目录结构

```text
|-- code
|   |-- src
|       |-- config.py           # 全局配置与超参（不含任何写死日期）
|       |-- data_utils.py       # 数据读取、字段标准化、后复权转换、标签构建
|       |-- featurework.py      # 203 维特征工程
|       |-- train.py            # 训练主脚本
|       |-- test.py             # 推理主脚本
|       |-- scorer.py           # 官方口径评分（单点收益 + B 阶段 NAV/夏普）
|-- data                        # 挂载目录：官方数据 train.csv / test.csv
|   |-- split_train_test.py
|   |-- result_example.csv
|   |-- README.md
|-- model                       # 训练产物（Docker 内）
|-- output                      # 挂载目录：result.csv
|-- temp                        # 挂载目录：中间结果
|-- test                        # 选手本地自测与 B 阶段模拟评测脚本
|-- organizer                   # 赛事方批量评测工具（多队伍 Docker 统一重训 + 20 点排名）
|-- get_stock_data_tushare.py   # Tushare 数据拉取脚本
|-- Dockerfile
|-- docker-compose.yml
|-- pyproject.toml / uv.lock
|-- init.sh / train.sh / test.sh / run.sh
|-- README.md / GUIDE.md
```

## 11. 其他注意事项

1. **可复现性**：固定 `seed=42`，在相同数据、依赖版本（`uv.lock`）与线程数下重复训练，模型文件与预测结果完全一致；
2. **禁止联网**：复现训练与推理过程不访问任何外部网络；
3. **防数据泄漏**：训练只使用挂载进来的数据；推理时特征严格截断到决策日 T；
4. **多进程**：`train.py` 与 `test.py` 入口使用 `spawn` 模式，请通过 `train.sh` / `test.sh` 或脚本入口运行。
