#!/bin/bash
# 推理预测：对决策日 T 选股，结果写入 output/result.csv
set -euo pipefail

cd /app 2>/dev/null || cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

python code/src/test.py "$@"
