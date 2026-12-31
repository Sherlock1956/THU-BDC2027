#!/bin/bash
# 一键运行入口：init -> train -> test
# 若镜像内已带训练好的模型、仅需对新的评测日做推理，可设置 BDC_SKIP_TRAIN=1 跳过训练
set -euo pipefail

cd /app 2>/dev/null || cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

/bin/bash ./init.sh

if [ "${BDC_SKIP_TRAIN:-0}" = "1" ] && [ -f model/lgbm_baseline.txt ]; then
    echo "[run] BDC_SKIP_TRAIN=1 且已存在模型，跳过训练"
else
    /bin/bash ./train.sh
fi

/bin/bash ./test.sh

echo "[run] 全部完成，预测结果位于 output/result.csv"
