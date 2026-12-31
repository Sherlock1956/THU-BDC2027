"""模拟 B 阶段评测：用固定模型在「历史 N 点 + 未来 M 点」上推理并计算 NAV 与夏普。

对应 2027 赛题 B 阶段口径：
- 模型只用 <= 2026-06-01 的数据训练（先运行 train.sh）；
- 在指定历史区间（2026-06-02 ~ 2027-05-21）随机抽取 N 个决策日；
- 在指定未来区间（2027-05-24 ~ 2027-06-04）抽取 M 个决策日；
- 每个决策日 T 只用 <= T 的数据算特征、打分选 Top-K，按 T+1 开盘买、T+5 开盘卖计算组合收益；
- 最终按 NAV = Π(1 + R_k) 排名，NAV 相同时按 Score = Mean(R) / Std(R) 排名。

用法（示例区间请按实际数据日期调整）：
    python test/evaluate_b_stage.py --data data/stock_data.csv \
        --hist-start 2025-06-02 --hist-end 2026-05-21 --hist-n 10 \
        --fut-start 2026-05-24 --fut-end 2026-06-04 --fut-n 10 --seed 2027
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'src'))

import config  # noqa: E402
from data_utils import load_price_data  # noqa: E402
from featurework import build_feature_table  # noqa: E402
from scorer import aggregate_b_stage, score_single_point  # noqa: E402


def _load_select_portfolio():
    """显式按路径加载 code/src/test.py，避免与 Python 标准库 test 包重名冲突。"""
    spec = importlib.util.spec_from_file_location('bdc_predict', os.path.join(ROOT, 'code', 'src', 'test.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.select_portfolio


def pick_days(all_days, start, end, n, rng, shuffle):
    days = np.array([d for d in all_days if pd.Timestamp(start) <= d <= pd.Timestamp(end)])
    if len(days) == 0:
        return []
    if n and n < len(days):
        days = np.sort(rng.choice(days, size=n, replace=False))
    return list(days)


def main():
    ap = argparse.ArgumentParser(description='模拟 B 阶段 20 点评测（NAV / 夏普）')
    ap.add_argument('--data', required=True, help='全量行情 CSV（需覆盖到最后一个评测日的 T+5）')
    ap.add_argument('--model-dir', default=config.MODEL_DIR, help='模型目录')
    ap.add_argument('--hist-start', required=True, help='历史评测区间起点')
    ap.add_argument('--hist-end', required=True, help='历史评测区间终点')
    ap.add_argument('--hist-n', type=int, default=10, help='历史随机抽样点数')
    ap.add_argument('--fut-start', required=True, help='未来评测区间起点')
    ap.add_argument('--fut-end', required=True, help='未来评测区间终点')
    ap.add_argument('--fut-n', type=int, default=10, help='未来评测点数（0 表示取区间内全部交易日）')
    ap.add_argument('--seed', type=int, default=2027,
                    help='历史抽样随机种子（仅供选手本地自测复现；官方正式评测使用不公开的随机种子）')
    ap.add_argument('--top-k', type=int, default=config.TOP_K, help='每日选股数量')
    ap.add_argument('--feature-processes', type=int, default=config.FEATURE_PROCESSES)
    ap.add_argument('--out', default=os.path.join(ROOT, 'temp', 'b_stage_detail.csv'), help='明细输出路径')
    args = ap.parse_args()

    select_portfolio = _load_select_portfolio()

    import lightgbm as lgb

    with open(os.path.join(args.model_dir, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    feature_cols = meta['feature_columns']
    model = lgb.Booster(model_file=os.path.join(args.model_dir, 'lgbm_baseline.txt'))

    prices = load_price_data(args.data)
    all_days = [pd.Timestamp(d) for d in np.sort(prices['date'].unique())]
    rng = np.random.default_rng(args.seed)
    hist_days = pick_days(all_days, args.hist_start, args.hist_end, args.hist_n, rng, True)
    fut_days = pick_days(all_days, args.fut_start, args.fut_end, args.fut_n or None, rng, False)
    eval_days = [('hist', d) for d in hist_days] + [('fut', d) for d in fut_days]
    if not eval_days:
        raise SystemExit('所选区间内没有交易日，请检查日期参数')

    print(f'历史评测点 {len(hist_days)} 个，未来评测点 {len(fut_days)} 个，共 {len(eval_days)} 个')
    print(f'模型训练窗口: {meta["train_window"]}，best_iteration={meta["best_iteration"]}')

    # 所有特征均为后视计算，在 <= 最大评测日 的数据上算一次再按日切片，与逐日重算等价
    max_T = max(d for _, d in eval_days)
    feat = build_feature_table(prices[prices['date'] <= max_T], n_processes=args.feature_processes)

    rows = []
    for tag, d in eval_days:
        day_feat = feat[feat['date'] == d].copy()
        if day_feat.empty:
            print(f'  [{tag}] {d.date()} 无特征数据，跳过')
            continue
        day_feat['score'] = model.predict(day_feat[feature_cols])
        day_feat['symbol_out'] = day_feat['symbol']
        pred = select_portfolio(day_feat, args.top_k)
        ret, _ = score_single_point(pred, prices, d, horizon=config.HOLD_HORIZON)
        picks = ','.join(pred['stock_id'].tolist())
        rows.append({'tag': tag, 'date': str(d.date()), 'stocks': picks, 'return': ret})
        print(f'  [{tag}] {d.date()}  {picks:16s}  R = {ret * 100:+.3f}%')

    detail = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    detail.to_csv(args.out, index=False)

    summary = aggregate_b_stage(detail['return'].tolist())
    print('\n========== B 阶段汇总 ==========')
    print(f"有效评测点数 : {summary['n_points']}")
    print(f"NAV (累计净值): {summary['NAV']:.6f}  ({(summary['NAV'] - 1) * 100:+.2f}%)")
    print(f"Score (Mean/Std): {summary['Score']:.4f}")
    print(f"单点均值 / 标准差: {summary['mean'] * 100:+.3f}% / {summary['std'] * 100:.3f}%")
    print(f"胜率         : {summary['win_rate'] * 100:.1f}%")
    print(f'明细已保存: {args.out}')


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
