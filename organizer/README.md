# 赛事方统一评测工具（organizer/）

本目录供**组委会**使用，用于对多支队伍提交的 Docker 镜像（`队伍名称.tar`）做统一重训、推理与排名。
选手无需使用本目录。

## 一、准备

1. 评测机：Linux + Docker（如需 GPU，安装 `nvidia-container-toolkit`），Python 环境安装本仓库依赖（`uv sync --frozen`）；
2. 将所有队伍的 `队伍名称.tar` 放入 `organizer/tars/`（或用 `--tar-list` 指定清单文件）；
3. 准备官方全量行情 CSV（Tushare 字段，见 `data/README.md`）。

## 二、B 阶段：统一重训 + 20 点排名

```bash
# 先空跑检查评测点与将执行的 docker 命令（不调用 docker）
python organizer/evaluate_teams.py --stage b \
    --tars-dir organizer/tars \
    --data /path/to/official_stock_data.csv \
    --dry-run

# 正式评测（3090 服务器单卡评测用 --gpus device=0，多卡可并行多开不同卡号）
python organizer/evaluate_teams.py --stage b \
    --tars-dir organizer/tars \
    --data /path/to/official_stock_data.csv \
    --gpus device=0
```

对每支队伍，脚本自动执行：

1. `docker load -i 队伍.tar`；
2. **统一重训**：将 2023-03-01 ~ 2026-06-01 数据写入 `data_train/train.csv` 挂载进容器，执行 `init.sh && train.sh`（默认限时 8 小时）；
3. `docker commit` 固化训练产物 `model/`，避免后续 20 次推理重复训练；
4. **20 点推理**：对历史随机 10 点（2026-06-02 ~ 2027-05-21）+ 未来 10 点（2027-05-24 ~ 2027-06-04），逐点将截至 T 日的数据挂载到 `/app/data/test.csv`，执行 `test.sh`（默认单点限时 5 分钟）；
5. 校验 `result.csv` 合法性，按 T+1 开盘买、T+5 开盘卖计算各点收益，汇总 **NAV** 与 **Score（Mean/Std）**，输出排行榜。

## 三、A 阶段：初筛结果复现核验

```bash
python organizer/evaluate_teams.py --stage a \
    --tars-dir organizer/tars \
    --data /path/to/official_stock_data.csv \
    --a-date 2027-05-14
```

## 四、公平性与合规保障

- **断网**：所有容器强制 `--network none`，落实"复现训练和预测时不得联网"；
- **统一资源与超时**：`--memory`（默认 24g，与代码规范一致）、`--cpus`（默认 16）、`--train-timeout`（默认 8h）、`--infer-timeout`（默认 300s），超时自动终止；
- **统一评测点且种子不公开**：公开仓库不设默认抽样种子；正式评测首次运行时现场随机生成种子，所有队伍评同一组日期，种子与日期记录在 `organizer/results/eval_points.json` 备查；增量续评时自动复用该种子，不会重新抽点（如需人工指定，可显式传 `--seed`）；
- **增量续评**：未来 10 点期间行情尚未到达的日期会自动跳过，补数据后重跑同一命令即可只评新增日期（已评结果保存在 `organizer/results/<队伍>/detail.csv`）；
- **失败隔离**：某支队伍训练失败、超时或输出非法，只标记该队 `status=failed` 并记录原因，不影响其他队伍。

## 五、输出文件

```text
organizer/results/
├── eval_points.json            # 本次评测使用的全部评测点
├── leaderboard_stage_b.csv     # 排行榜（按 NAV 降序、Score 降序）
└── <队伍名>/
    ├── detail.csv              # 各评测点选股、权重、收益、推理耗时、错误信息
    └── docker.log              # 容器完整标准输出日志
```
