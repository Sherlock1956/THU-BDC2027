#!/bin/bash
# 训练模型：读取 data/train.csv，模型保存到 model/
set -euo pipefail

cd /app 2>/dev/null || cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

python code/src/train.py "$@"
