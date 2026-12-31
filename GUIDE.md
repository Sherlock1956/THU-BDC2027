# THU-BDC2027 操作指南

## 一、配置环境

推荐使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境：

```bash
uv sync --frozen
source .venv/bin/activate      # Linux
# .\.venv\Scripts\activate     # Windows
```

`ta-lib>=0.8` 已提供内置 C 库的预编译 wheel，正常情况下无需手工编译 TA-Lib。

## 二、准备数据

1. 将官方下发的数据放入 `data/` 目录：训练用 `data/train.csv`，推理用 `data/test.csv`（若不存在 `test.csv`，推理会直接使用 `train.csv`）。
2. 字段格式见 `data/README.md`。
3. 本地实验可用 Tushare 拉取历史数据并切分：

```bash
export TUSHARE_TOKEN="你的token"
python get_stock_data_tushare.py --start 20230301 --end 20270228 --output data/stock_data.csv
python data/split_train_test.py --input data/stock_data.csv \
    --train-start 20230301 --train-end 20260601 \
    --test-start 20230301 --test-end 20260814
```

> 注意：`test.csv` 需要包含决策日 T 之前的历史数据（用于计算均线、波动率等指标），代码自动取其最后一个交易日作为决策日 T。

## 三、训练与预测

```bash
sh train.sh     # 训练，模型保存在 model/
sh test.sh      # 预测，结果保存在 output/result.csv
```

对历史某一天做预测：

```bash
python code/src/test.py --data data/stock_data.csv --date 2026-08-14
```

本地评分：

```bash
python test/score_self.py --pred output/result.csv --data data/stock_data.csv --date 2026-08-14
python test/evaluate_b_stage.py --data data/stock_data.csv \
    --hist-start 2025-06-02 --hist-end 2026-05-21 --hist-n 10 \
    --fut-start 2026-05-24 --fut-end 2026-06-04 --fut-n 10
```

## 四、打包 Docker

```bash
# 1) 构建镜像（linux/amd64，镜像名 bdc2027）
docker buildx build --platform linux/amd64 -t bdc2027:latest .

# 2) 导出为 tar 文件提交（文件名：队伍名称.tar）
docker save -o 队伍名称.tar bdc2027:latest
```

## 五、可运行性验证（提交前务必完成）

1. **本机直接运行**：`sh train.sh && sh test.sh`，确认 `output/result.csv` 生成且格式合法；
2. **Docker 完整运行**：在仓库根目录执行 `docker compose up`，容器自动完成"训练 + 推理"并退出，确认 `./output/result.csv` 生成；
3. **模拟组委会加载镜像**：删除本地镜像后 `docker load -i 队伍名称.tar && docker compose up`，确认结果与本机一致；
4. **复现性检查**：连续运行两次训练，对比两次 `output/result.csv` 完全一致。
