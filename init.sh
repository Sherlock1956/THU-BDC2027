#!/bin/bash
# 环境自检：确认 Python 依赖可用、挂载目录可写
set -euo pipefail

cd /app 2>/dev/null || cd "$(dirname "$0")"

python - <<'EOF'
import lightgbm, numpy, pandas, talib
print(f'[init] numpy={numpy.__version__} pandas={pandas.__version__} '
      f'lightgbm={lightgbm.__version__} ta-lib={talib.__version__}')
EOF

mkdir -p data model output temp
for d in data model output temp; do
    if [ ! -w "$d" ]; then
        echo "[init] 目录不可写: $d" >&2
        exit 1
    fi
done

echo "[init] 环境检查通过"
