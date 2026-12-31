# THU-BDC2027 Baseline 镜像
# Baseline 基于 LightGBM（CPU 训练，确定性可复现），无需 CUDA；
# 若选手使用深度学习模型，可自行改为 nvidia/cuda 基础镜像以使用 RTX 3090 GPU。
FROM python:3.12-slim-bookworm

# LightGBM 运行需要 OpenMP 运行时 libgomp1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 使用 uv 按 uv.lock 精确安装依赖（ta-lib>=0.8 的 wheel 已内置 C 库，无需源码编译）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 先拷贝依赖清单以利用构建缓存
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# 拷贝全部项目文件（代码、脚本、模型等）
COPY . .

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN mkdir -p /app/data /app/model /app/output /app/temp && \
    chmod +x /app/init.sh /app/train.sh /app/test.sh /app/run.sh

# 默认一键运行：环境自检 -> 训练 -> 推理，完成后容器自动退出
CMD ["/bin/bash", "/app/run.sh"]
