"""THU-BDC2027 Baseline 全局配置。

设计原则：
1. 所有路径均可通过环境变量覆盖，方便 Docker 挂载与本地调试；
2. 不写死任何训练/预测日期，训练窗口随输入数据的最后一个交易日自动滚动，
   以适配官方"用 2023-03-01 ~ 2026-06-01 数据重训、再在 20 个评测点上推理"的赛制。
"""
import os

# ---------------------------------------------------------------------------
# 路径配置（Docker 内默认为 /app 下的对应目录）
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))

DATA_DIR = os.environ.get('BDC_DATA_DIR', os.path.join(APP_ROOT, 'data'))
MODEL_DIR = os.environ.get('BDC_MODEL_DIR', os.path.join(APP_ROOT, 'model'))
OUTPUT_DIR = os.environ.get('BDC_OUTPUT_DIR', os.path.join(APP_ROOT, 'output'))
TEMP_DIR = os.environ.get('BDC_TEMP_DIR', os.path.join(APP_ROOT, 'temp'))

# 训练数据：默认读取挂载目录下的 train.csv
TRAIN_DATA_PATH = os.environ.get('BDC_TRAIN_DATA', os.path.join(DATA_DIR, 'train.csv'))
# 推理数据：若挂载目录下存在 test.csv 则优先使用，否则回退到训练数据
TEST_DATA_PATH = os.environ.get('BDC_TEST_DATA', os.path.join(DATA_DIR, 'test.csv'))

MODEL_PATH = os.path.join(MODEL_DIR, 'lgbm_baseline.txt')
MODEL_META_PATH = os.path.join(MODEL_DIR, 'meta.json')
RESULT_PATH = os.path.join(OUTPUT_DIR, 'result.csv')

# ---------------------------------------------------------------------------
# 赛题口径
# ---------------------------------------------------------------------------
HOLD_HORIZON = 5          # T+1 开盘买入，T+5 开盘卖出
TOP_K = 2                 # 每日持仓股票数（<=5）
WEIGHT_PER_STOCK = 0.5    # Top2 等权，权重合计 1.0（<=1，剩余为现金）
MAX_STOCKS = 5            # 赛题上限
SYMBOL_WITH_SUFFIX = False  # result.csv 输出 6 位代码（如 600372），与官方示例一致

# ---------------------------------------------------------------------------
# 训练窗口与验证（相对训练数据最后一个交易日动态计算）
# ---------------------------------------------------------------------------
TRAIN_MONTHS = 20         # 滚动训练窗口长度（月）；窗口扫描实验中的最优点
EARLY_STOP_DAYS = 40      # 训练段尾部留作 LightGBM 早停验证的交易日数
LABEL_MODE = 'excess'     # 超额收益标签：个股收益 - 当日全截面均值

# ---------------------------------------------------------------------------
# LightGBM 超参数（固定随机种子，保证从训练开始可复现）
# ---------------------------------------------------------------------------
SEED = 42
# 与冠军方案完全一致的 LightGBM 参数（CPU 固定线程 + 固定 seed 下训练结果可逐字节复现）
LGBM_PARAMS = {
    'objective': 'regression',
    'num_leaves': 63,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'seed': SEED,
    'verbose': -1,
}
NUM_BOOST_ROUND = 500
EARLY_STOP_ROUNDS = 50

# ---------------------------------------------------------------------------
# 运行资源
# ---------------------------------------------------------------------------
NUM_THREADS = int(os.environ.get('BDC_NUM_THREADS', min(16, max(1, os.cpu_count() or 4))))
FEATURE_PROCESSES = int(os.environ.get('BDC_FEATURE_PROCESSES', min(10, max(1, os.cpu_count() or 4))))
