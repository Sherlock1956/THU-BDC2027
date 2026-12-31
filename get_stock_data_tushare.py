"""从 Tushare 拉取 A 股日线数据，输出与 2027 官方数据一致的字段格式。

输出列（与赛题描述一致）：
    tradedate, symbol, high, low, open, close, adjclose, volume, amount
其中：
    tradedate  YYYYMMDD
    symbol     Tushare 代码（如 000001.SZ / 600000.SH）
    open/high/low/close  未复权价格
    adjclose   后复权收盘价 = close × adj_factor（Tushare adj_factor 以上市首日为 1）
    volume     成交量（手）
    amount     成交额（千元）

Token 通过环境变量传入，不要写进代码：
    export TUSHARE_TOKEN="你的token"
    python get_stock_data_tushare.py --start 20230301 --end 20270228 --output data/stock_data.csv

可选：只拉某个指数的成分股（本地快速试验用）：
    python get_stock_data_tushare.py --start 20230301 --end 20270228 --index 000300.SH
"""
import argparse
import os
import time

import pandas as pd

OUT_COLS = ['tradedate', 'symbol', 'high', 'low', 'open', 'close', 'adjclose', 'volume', 'amount']


def parse_args():
    ap = argparse.ArgumentParser(description='从 Tushare 拉取 A 股日线（2027 官方字段格式）')
    ap.add_argument('--start', required=True, help='开始日期 YYYYMMDD，如 20230301')
    ap.add_argument('--end', required=True, help='结束日期 YYYYMMDD，如 20270228')
    ap.add_argument('--output', default='data/stock_data.csv', help='输出 CSV 路径')
    ap.add_argument('--index', default=None, help='可选：仅拉取该指数最新成分股（如 000300.SH）')
    ap.add_argument('--mode', default='auto', choices=['auto', 'by_date', 'by_stock'],
                    help='拉取方式：by_date 按交易日全市场拉（全 A 股最快，且自动含退市股）；'
                         'by_stock 逐只股票拉（适合指定指数成分股）；auto 为全市场用 by_date、指定指数用 by_stock')
    ap.add_argument('--include-delisted', action='store_true',
                    help='by_stock 模式下同时包含已退市(D)与暂停上市(P)股票，避免幸存者偏差')
    ap.add_argument('--exclude-bj', action='store_true', help='排除北交所(.BJ)股票')
    ap.add_argument('--cache-dir', default='temp/tushare_cache', help='缓存目录（支持断点续拉）')
    ap.add_argument('--sleep', type=float, default=0.15, help='每次请求间隔（秒），防限频')
    ap.add_argument('--retries', type=int, default=4, help='单只股票失败重试次数')
    ap.add_argument('--limit', type=int, default=None, help='仅拉前 N 只（调试用）')
    return ap.parse_args()


def call_with_retry(fn, retries, sleep, desc):
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            if i == retries - 1:
                raise
            wait = sleep * (2 ** i) * 10
            print(f'  [重试 {i + 1}/{retries}] {desc}: {e}，{wait:.1f}s 后重试')
            time.sleep(wait)


def get_universe(pro, index_code, include_delisted=False, exclude_bj=False):
    if index_code:
        today = pd.Timestamp.today().strftime('%Y%m%d')
        start = (pd.Timestamp.today() - pd.DateOffset(months=3)).strftime('%Y%m%d')
        w = pro.index_weight(index_code=index_code, start_date=start, end_date=today)
        if w.empty:
            raise RuntimeError(f'未获取到指数 {index_code} 的成分股权重')
        latest = w[w['trade_date'] == w['trade_date'].max()]
        codes = sorted(latest['con_code'].unique().tolist())
    else:
        statuses = ['L', 'D', 'P'] if include_delisted else ['L']
        frames = [pro.stock_basic(exchange='', list_status=s, fields='ts_code,list_date') for s in statuses]
        basic = pd.concat(frames, ignore_index=True).dropna(subset=['ts_code'])
        codes = sorted(basic['ts_code'].unique().tolist())
    if exclude_bj:
        codes = [c for c in codes if not c.endswith('.BJ')]
    return codes


def fetch_by_date(pro, start, end, cache_dir, retries, sleep, exclude_bj=False):
    """按交易日拉取全市场日线与复权因子（全 A 股推荐，请求数比逐股少 5~10 倍，且自动包含退市股）。"""
    cal = pro.trade_cal(exchange='SSE', start_date=start, end_date=end, is_open='1')
    dates = sorted(cal['cal_date'].astype(str).tolist())
    print(f'按交易日拉取：共 {len(dates)} 个交易日（{start} ~ {end}）')
    os.makedirs(cache_dir, exist_ok=True)
    for i, d in enumerate(dates, 1):
        cache_path = os.path.join(cache_dir, f'market_{d}.csv')
        if os.path.exists(cache_path):
            continue
        try:
            daily = call_with_retry(lambda: pro.daily(trade_date=d), retries, sleep, f'{d} daily')
            time.sleep(sleep)
            adj = call_with_retry(lambda: pro.adj_factor(trade_date=d), retries, sleep, f'{d} adj_factor')
            if daily is None or daily.empty:
                continue
            df = daily.merge(adj[['ts_code', 'adj_factor']], on='ts_code', how='left')
            df['adj_factor'] = df['adj_factor'].ffill().bfill()
            out = pd.DataFrame({
                'tradedate': d,
                'symbol': df['ts_code'],
                'high': df['high'],
                'low': df['low'],
                'open': df['open'],
                'close': df['close'],
                'adjclose': (df['close'] * df['adj_factor']).round(4),
                'volume': df['vol'],
                'amount': df['amount'],
            })
            if exclude_bj:
                out = out[~out['symbol'].astype(str).str.endswith('.BJ')]
            out.to_csv(cache_path, index=False)
            if i % 50 == 0 or i == len(dates):
                print(f'  [{i}/{len(dates)}] {d} ✓ {len(out)} 行')
        except Exception as e:
            print(f'  [{i}/{len(dates)}] {d} ✗ {e}')
        time.sleep(sleep)


def fetch_one(pro, ts_code, start, end, retries, sleep):
    def _daily():
        return pro.daily(ts_code=ts_code, start_date=start, end_date=end)

    def _adj():
        return pro.adj_factor(ts_code=ts_code, start_date=start, end_date=end)

    daily = call_with_retry(_daily, retries, sleep, f'{ts_code} daily')
    time.sleep(sleep)
    adj = call_with_retry(_adj, retries, sleep, f'{ts_code} adj_factor')
    if daily is None or daily.empty:
        return pd.DataFrame(columns=OUT_COLS)

    df = daily.merge(adj[['trade_date', 'adj_factor']], on='trade_date', how='left')
    df['adj_factor'] = df['adj_factor'].ffill().bfill()
    out = pd.DataFrame({
        'tradedate': df['trade_date'].astype(str),
        'symbol': ts_code,
        'high': df['high'],
        'low': df['low'],
        'open': df['open'],
        'close': df['close'],
        'adjclose': (df['close'] * df['adj_factor']).round(4),
        'volume': df['vol'],
        'amount': df['amount'],
    })
    return out.sort_values('tradedate').reset_index(drop=True)


def main():
    args = parse_args()
    token = os.environ.get('TUSHARE_TOKEN')
    if not token:
        raise SystemExit('请先设置环境变量 TUSHARE_TOKEN（不要把 token 写进代码）')

    import tushare as ts
    ts.set_token(token)
    pro = ts.pro_api()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    mode = args.mode
    if mode == 'auto':
        mode = 'by_stock' if args.index else 'by_date'

    if mode == 'by_date':
        fetch_by_date(pro, args.start, args.end, args.cache_dir, args.retries, args.sleep, args.exclude_bj)
        files = sorted(f for f in os.listdir(args.cache_dir) if f.startswith('market_') and f.endswith('.csv'))
        parts = [pd.read_csv(os.path.join(args.cache_dir, f), dtype={'tradedate': str, 'symbol': str}) for f in files]
        parts = [p for p in parts if not p.empty]
        if not parts:
            raise SystemExit('没有拉到任何数据')
        full = pd.concat(parts, ignore_index=True)
        full = full.drop_duplicates(subset=['symbol', 'tradedate']).sort_values(['symbol', 'tradedate'])
        full.to_csv(args.output, index=False, columns=OUT_COLS)
        print(f'\n完成: {args.output}，共 {len(full):,} 行，{full["symbol"].nunique()} 只股票，'
              f'日期 {full["tradedate"].min()} ~ {full["tradedate"].max()}')
        return

    codes = get_universe(pro, args.index, args.include_delisted, args.exclude_bj)
    if args.limit:
        codes = codes[:args.limit]
    print(f'待拉取股票数: {len(codes)}，区间 {args.start} ~ {args.end}')

    failed = []
    for i, code in enumerate(codes, 1):
        cache_path = os.path.join(args.cache_dir, f'{code}_{args.start}_{args.end}.csv')
        if os.path.exists(cache_path):
            print(f'[{i}/{len(codes)}] {code} 已缓存，跳过')
            continue
        try:
            df = fetch_one(pro, code, args.start, args.end, args.retries, args.sleep)
            df.to_csv(cache_path, index=False)
            print(f'[{i}/{len(codes)}] {code} ✓ {len(df)} 行')
        except Exception as e:
            print(f'[{i}/{len(codes)}] {code} ✗ {e}')
            failed.append(code)
        time.sleep(args.sleep)

    parts = []
    for code in codes:
        cache_path = os.path.join(args.cache_dir, f'{code}_{args.start}_{args.end}.csv')
        if os.path.exists(cache_path):
            d = pd.read_csv(cache_path, dtype={'tradedate': str, 'symbol': str})
            if not d.empty:
                parts.append(d)
    if not parts:
        raise SystemExit('没有拉到任何数据')

    full = pd.concat(parts, ignore_index=True)
    full = full.drop_duplicates(subset=['symbol', 'tradedate']).sort_values(['symbol', 'tradedate'])
    full.to_csv(args.output, index=False, columns=OUT_COLS)
    print(f'\n完成: {args.output}，共 {len(full):,} 行，{full["symbol"].nunique()} 只股票，'
          f'日期 {full["tradedate"].min()} ~ {full["tradedate"].max()}')
    if failed:
        fail_path = os.path.join(os.path.dirname(os.path.abspath(args.output)), 'failed_stocks.csv')
        pd.DataFrame({'symbol': failed}).to_csv(fail_path, index=False)
        print(f'失败 {len(failed)} 只，已记录到 {fail_path}（重跑本脚本会自动续拉）')


if __name__ == '__main__':
    main()
