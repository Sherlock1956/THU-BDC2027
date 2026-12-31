"""本地自测评分：校验 output/result.csv 合法性，并计算单个决策日的组合收益率。

用法：
    python test/score_self.py --pred output/result.csv --data data/stock_data.csv --date 2026-08-14
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'src'))

import pandas as pd  # noqa: E402

import config  # noqa: E402
from scorer import load_prices, score_single_point  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='单点评分自测')
    ap.add_argument('--pred', default=os.path.join(ROOT, 'output', 'result.csv'), help='预测结果 CSV')
    ap.add_argument('--data', required=True, help='包含决策日之后至少 5 个交易日行情的完整 CSV')
    ap.add_argument('--date', required=True, help='决策日 T（YYYY-MM-DD）')
    args = ap.parse_args()

    pred = pd.read_csv(args.pred, dtype={'stock_id': str})
    prices = load_prices(args.data)
    ret, detail = score_single_point(pred, prices, args.date, horizon=config.HOLD_HORIZON)
    print(detail.to_string(index=False))
    print(f'\n决策日 {args.date} 组合收益率: {ret:.6f} ({ret * 100:.3f}%)')


if __name__ == '__main__':
    main()
