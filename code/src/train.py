"""THU-BDC2027 Baseline 训练脚本（LightGBM 回归 + 超额收益标签 + 超跌反转因子）。

流程：
1. 读取训练数据（默认 data/train.csv），统一转换为后复权价格；
2. 动态确定训练窗口：以数据最后一个交易日为终点，往前推 TRAIN_MONTHS（默认 20）个月，
   不写死任何日期，从而自动适配官方 2023-03-01 ~ 2026-06-01 的重训口径；
3. 构建标签：T+1 开盘买入、T+5 开盘卖出的收益率，减去当日全截面均值（超额收益）；
   注意：最后 5 个交易日因缺少未来数据而无标签，会自动从训练集中剔除（天然防泄漏）；
4. 训练段最后 EARLY_STOP_DAYS（默认 40）个交易日作为早停验证集；
5. 训练 LightGBM 回归模型，保存模型、特征清单与元信息到 model/。

用法：
    python code/src/train.py
    python code/src/train.py --data data/train.csv --model-dir model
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
from data_utils import build_label_table, load_price_data  # noqa: E402
from featurework import build_feature_table, get_feature_columns  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description='THU-BDC2027 Baseline 训练')
    ap.add_argument('--data', default=config.TRAIN_DATA_PATH, help='训练数据 CSV 路径')
    ap.add_argument('--model-dir', default=config.MODEL_DIR, help='模型输出目录')
    ap.add_argument('--train-months', type=int, default=config.TRAIN_MONTHS, help='滚动训练窗口（月）')
    ap.add_argument('--train-start', default=None, help='可选：显式指定训练窗口起点（默认按 train-months 自动回推）')
    ap.add_argument('--train-end', default=None, help='可选：显式指定训练数据截止日（默认取数据最后一天）')
    ap.add_argument('--seed', type=int, default=config.SEED, help='随机种子')
    ap.add_argument('--num-threads', type=int, default=config.NUM_THREADS, help='LightGBM 线程数')
    ap.add_argument('--feature-processes', type=int, default=config.FEATURE_PROCESSES, help='特征工程进程数')
    return ap.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(config.TEMP_DIR, exist_ok=True)

    print(f'[1/5] 读取训练数据: {args.data}')
    df = load_price_data(args.data)
    if args.train_end:
        df = df[df['date'] <= pd.Timestamp(args.train_end)].reset_index(drop=True)
    data_start, data_end = df['date'].min(), df['date'].max()
    num_stocks = int(df['symbol'].nunique())
    print(f'      股票数 {num_stocks}，行数 {len(df):,}，区间 {data_start.date()} ~ {data_end.date()}')

    # 动态滚动训练窗口：以数据最后一天为终点往前推 train_months 个月
    if args.train_start:
        window_start = max(data_start, pd.Timestamp(args.train_start))
    else:
        window_start = max(data_start, data_end - pd.DateOffset(months=args.train_months))
    print(f'[2/5] 训练窗口: {window_start.date()} ~ {data_end.date()}')

    print(f'[3/5] 特征工程（{args.feature_processes} 进程）...')
    feat = build_feature_table(df, n_processes=args.feature_processes)
    feature_cols = get_feature_columns(feat)
    print(f'      特征维度: {len(feature_cols)}，特征表行数: {len(feat):,}')

    print('[4/5] 构建超额收益标签（T+1 开盘 → T+5 开盘）...')
    labels = build_label_table(df, horizon=config.HOLD_HORIZON)
    del df
    feat = feat.merge(labels, on=['symbol', 'date'], how='left', copy=False)
    del labels
    # 超额收益：减去当日全截面均值，剔除大盘涨跌（beta），只学截面相对强弱
    feat['label'] = (feat['label'] - feat.groupby('date')['label'].transform('mean')).astype(np.float32)

    train_mask = (feat['date'] >= window_start) & (feat['date'] <= data_end) & feat['label'].notna()
    train_df = feat.loc[train_mask]
    train_days = np.sort(train_df['date'].unique())
    if len(train_days) <= config.EARLY_STOP_DAYS + 5:
        raise ValueError(f'有效训练交易日仅 {len(train_days)} 天，不足以划分早停验证集')
    es_start = train_days[-config.EARLY_STOP_DAYS]
    is_es = (train_df['date'] >= es_start).values
    # 只把训练真正用到的列拷出来，随后立即释放全量特征表，显著降低全 A 股峰值内存
    X_tr = train_df.loc[~is_es, feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_tr = train_df.loc[~is_es, 'label'].to_numpy(dtype=np.float32, copy=True)
    X_es = train_df.loc[is_es, feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_es = train_df.loc[is_es, 'label'].to_numpy(dtype=np.float32, copy=True)
    n_tr, n_es = len(X_tr), len(X_es)
    del train_df, feat
    gc.collect()
    print(f'      训练样本 {n_tr:,} 行（{len(train_days) - config.EARLY_STOP_DAYS} 天），'
          f'早停验证 {n_es:,} 行（{config.EARLY_STOP_DAYS} 天，自 {pd.Timestamp(es_start).date()} 起）')

    print(f'[5/5] 训练 LightGBM（seed={args.seed}）...')
    import lightgbm as lgb

    params = dict(config.LGBM_PARAMS)
    params.update({
        'seed': args.seed,
        'num_threads': args.num_threads,
    })
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols, free_raw_data=True)
    dval = lgb.Dataset(X_es, label=y_es, reference=dtrain, free_raw_data=True)
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=config.NUM_BOOST_ROUND,
        valid_sets=[dval],
        valid_names=['val'],
        callbacks=[lgb.early_stopping(config.EARLY_STOP_ROUNDS, verbose=True), lgb.log_evaluation(50)],
    )
    del X_tr, y_tr, X_es, y_es, dtrain, dval
    gc.collect()

    model_path = os.path.join(args.model_dir, os.path.basename(config.MODEL_PATH))
    model.save_model(model_path, num_iteration=model.best_iteration)

    imp = pd.DataFrame({
        'feature': feature_cols,
        'importance_gain': model.feature_importance(importance_type='gain'),
    }).sort_values('importance_gain', ascending=False)
    imp.to_csv(os.path.join(args.model_dir, 'feature_importance.csv'), index=False)

    meta = {
        'model_file': os.path.basename(model_path),
        'feature_columns': feature_cols,
        'num_features': len(feature_cols),
        'best_iteration': int(model.best_iteration),
        'best_val_l2': float(model.best_score['val']['l2']),
        'seed': args.seed,
        'label_mode': config.LABEL_MODE,
        'hold_horizon': config.HOLD_HORIZON,
        'train_months': args.train_months,
        'train_window': [str(window_start.date()), str(data_end.date())],
        'data_range': [str(data_start.date()), str(data_end.date())],
        'num_stocks': int(num_stocks),
        'train_rows': int(n_tr),
        'val_rows': int(n_es),
        'top_k': config.TOP_K,
        'weight_per_stock': config.WEIGHT_PER_STOCK,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    with open(os.path.join(args.model_dir, os.path.basename(config.MODEL_META_PATH)), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f'\n训练完成，用时 {meta["elapsed_sec"]}s，best_iteration={model.best_iteration}')
    print(f'模型已保存: {model_path}')
    print('Top10 重要特征:', imp.head(10)['feature'].tolist())


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
