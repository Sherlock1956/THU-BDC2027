"""THU-BDC2027 Baseline 推理脚本：对决策日 T 打分，输出 Top-K 股票与权重到 output/result.csv。

默认对输入数据的最后一个交易日做预测（组委会只需把截断到 T 的数据挂载进 data/ 即可复现任意评测点）；
也可用 --date 显式指定历史决策日 T（推理只使用 <= T 的数据，严格无未来信息）。

用法：
    python code/src/test.py
    python code/src/test.py --date 2026-08-14
    python code/src/test.py --data data/train.csv --output output/result.csv
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

import config  # noqa: E402
from data_utils import load_price_data, resolve_predict_data_path, strip_symbol  # noqa: E402
from featurework import build_feature_table  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description='THU-BDC2027 Baseline 推理')
    ap.add_argument('--data', default=None, help='推理数据 CSV（默认优先 data/test.csv，否则 data/train.csv）')
    ap.add_argument('--date', default=None, help='决策日 T（YYYY-MM-DD），默认取数据最后一个交易日')
    ap.add_argument('--model-dir', default=config.MODEL_DIR, help='模型目录')
    ap.add_argument('--output', default=config.RESULT_PATH, help='预测结果输出路径')
    ap.add_argument('--top-k', type=int, default=config.TOP_K, help='选股数量（<=5）')
    ap.add_argument('--feature-processes', type=int, default=config.FEATURE_PROCESSES, help='特征工程进程数')
    ap.add_argument('--num-threads', type=int, default=config.NUM_THREADS, help='LightGBM 推理线程数')
    return ap.parse_args()


def select_portfolio(scored_day, top_k):
    """按模型分降序选 Top-K，等权分配；权重之和 <= 1，其余视为现金。"""
    top_k = max(1, min(int(top_k), config.MAX_STOCKS))
    picked = scored_day.sort_values('score', ascending=False).head(top_k).copy()
    if picked.empty:
        return pd.DataFrame(columns=['stock_id', 'weight'])
    weight = round(1.0 / top_k, 6)
    # 修正四舍五入导致的权重和溢出
    if weight * len(picked) > 1.0:
        weight = float(np.floor(1e6 / len(picked)) / 1e6)
    out = pd.DataFrame({
        'stock_id': picked['symbol_out'].values,
        'weight': [weight] * len(picked),
    })
    return out


def main():
    args = parse_args()
    t0 = time.time()

    data_path = args.data or resolve_predict_data_path(config.TRAIN_DATA_PATH, config.TEST_DATA_PATH)
    meta_path = os.path.join(args.model_dir, os.path.basename(config.MODEL_META_PATH))
    model_path = os.path.join(args.model_dir, os.path.basename(config.MODEL_PATH))
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'找不到模型文件 {model_path}，请先运行 train.sh')

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    feature_cols = meta['feature_columns']

    print(f'[1/4] 读取推理数据: {data_path}')
    df = load_price_data(data_path)
    if args.date:
        target_date = pd.Timestamp(args.date)
        avail = df.loc[df['date'] <= target_date, 'date']
        if avail.empty:
            raise ValueError(f'数据中没有 <= {args.date} 的交易日')
        decision_date = avail.max()
    else:
        decision_date = df['date'].max()

    # 严格截断到决策日，杜绝任何未来信息进入特征
    df = df[df['date'] <= decision_date].reset_index(drop=True)
    print(f'      决策日 T = {decision_date.date()}，可用股票 {df["symbol"].nunique()} 只，'
          f'数据起点 {df["date"].min().date()}')

    print(f'[2/4] 特征工程（{args.feature_processes} 进程）...')
    feat = build_feature_table(df, n_processes=args.feature_processes)
    day_feat = feat[feat['date'] == decision_date].copy()
    del feat, df
    gc.collect()
    if day_feat.empty:
        raise ValueError(f'决策日 {decision_date.date()} 没有可打分的股票')
    missing = [c for c in feature_cols if c not in day_feat.columns]
    if missing:
        raise ValueError(f'特征缺失: {missing[:10]}')

    print('[3/4] 模型打分...')
    import lightgbm as lgb

    model = lgb.Booster(model_file=model_path)
    day_feat['score'] = model.predict(day_feat[feature_cols], num_threads=args.num_threads)
    day_feat['symbol_out'] = day_feat['symbol'] if not config.SYMBOL_WITH_SUFFIX else day_feat['symbol'].map(strip_symbol)
    print(f'      候选股票 {len(day_feat)} 只')

    print('[4/4] 生成选股结果...')
    result = select_portfolio(day_feat, args.top_k)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    result.to_csv(args.output, index=False, encoding='utf-8')

    # 同时在 temp/ 留一份带分数的明细，便于排查
    os.makedirs(config.TEMP_DIR, exist_ok=True)
    dbg = day_feat.sort_values('score', ascending=False).head(20)[['symbol', 'date', 'score']]
    dbg.to_csv(os.path.join(config.TEMP_DIR, f'scores_{decision_date.strftime("%Y%m%d")}.csv'), index=False)

    print(f'\n预测完成（决策日 {decision_date.date()}，用时 {time.time() - t0:.1f}s），结果已写入 {args.output}:')
    print(result.to_string(index=False))


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
