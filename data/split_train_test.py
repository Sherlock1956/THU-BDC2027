"""按日期把全量行情切分为 train.csv 与 test.csv（本地自测用）。

示例：
    python data/split_train_test.py --input data/stock_data.csv \
        --train-start 20230301 --train-end 20260601 \
        --test-start 20230301 --test-end 20260814

说明：
- B 阶段训练只需要 <= 2026-06-01 的数据，因此 train.csv 截止到 20260601；
- 推理时需要 T 日之前的历史数据来计算技术指标，所以 test.csv 应当包含从起点到决策日 T 的全部历史，
  代码会自动取 test.csv 的最后一个交易日作为决策日 T。
"""
import argparse
import os

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser(description='按日期切分 train.csv / test.csv')
    ap.add_argument('--input', default='data/stock_data.csv', help='全量行情 CSV')
    ap.add_argument('--output-dir', default='data', help='输出目录')
    ap.add_argument('--train-start', required=True, help='训练集开始日期（YYYYMMDD 或 YYYY-MM-DD）')
    ap.add_argument('--train-end', required=True, help='训练集结束日期')
    ap.add_argument('--test-start', required=True, help='推理数据开始日期（需含足够历史）')
    ap.add_argument('--test-end', required=True, help='推理数据结束日期（即决策日 T）')
    return ap.parse_args()


def _ts(s):
    s = str(s).strip()
    return pd.to_datetime(s, format='%Y%m%d') if s.isdigit() and len(s) == 8 else pd.to_datetime(s)


def main():
    args = parse_args()
    df = pd.read_csv(args.input, dtype={'symbol': str, 'tradedate': str, '股票代码': str})
    date_col = 'tradedate' if 'tradedate' in df.columns else '日期'
    dates = pd.to_datetime(df[date_col], format='%Y%m%d', errors='coerce') if date_col == 'tradedate' \
        else pd.to_datetime(df[date_col], errors='coerce')

    os.makedirs(args.output_dir, exist_ok=True)
    for name, s, e in [('train.csv', args.train_start, args.train_end), ('test.csv', args.test_start, args.test_end)]:
        ts_s, ts_e = _ts(s), _ts(e)
        sub = df[(dates >= ts_s) & (dates <= ts_e)].copy()
        out_path = os.path.join(args.output_dir, name)
        sub.to_csv(out_path, index=False)
        print(f'{name}: {len(sub):,} 行，区间 {s} ~ {e} -> {out_path}')


if __name__ == '__main__':
    main()
