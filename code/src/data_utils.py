"""数据读取、字段标准化与后复权处理。

2027 赛题官方数据来自 Tushare，字段为：
    tradedate, symbol, high, low, open, close, adjclose(后复权), volume(手), amount(千元)

关键点：官方只直接给出后复权收盘价 adjclose，open/high/low 是未复权价格。
本模块用复权因子 factor = adjclose / close 把 open/high/low 一并转换为后复权价格，
保证技术指标与 T+1→T+5 开盘价收益标签在除权除息日不会出现虚假跳空。

同时为便于迁移，也兼容 2026 年的 baostock 中文列格式（该格式本身已是全后复权）。
"""
import os

import numpy as np
import pandas as pd

REQUIRED_TUSHARE_COLS = {'tradedate', 'symbol', 'open', 'high', 'low', 'close', 'volume'}
REQUIRED_LEGACY_COLS = {'股票代码', '日期', '开盘', '收盘', '最高', '最低', '成交量'}

# 统一后的内部列名（全部价格为后复权口径）
INTERNAL_COLS = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'vwap', 'raw_close', 'symbol_full']


def strip_symbol(code):
    """把 '000001.SZ' / 'sh.600000' / '600000.SH' 统一成 6 位数字代码。"""
    s = str(code).strip()
    if '.' in s:
        left, right = s.split('.', 1)
        s = right if right.isdigit() else left
    digits = ''.join(ch for ch in s if ch.isdigit())
    return digits.zfill(6)[-6:] if digits else s


def _parse_dates(series):
    """兼容 '20230301' 与 '2023-03-01' / '2023/3/1' 等日期写法。"""
    s = series.astype(str).str.strip()
    compact = s.str.fullmatch(r'\d{8}')
    out = pd.Series(pd.NaT, index=s.index, dtype='datetime64[ns]')
    if compact.any():
        out.loc[compact] = pd.to_datetime(s[compact], format='%Y%m%d', errors='coerce')
    if (~compact).any():
        out.loc[~compact] = pd.to_datetime(s[~compact], errors='coerce')
    return out


def load_price_data(path):
    """读取行情 CSV，返回统一的后复权 DataFrame（按 symbol, date 升序）。

    返回列：
        symbol      6 位股票代码（如 '600372'）
        symbol_full 原始代码（如 '600372.SH'）
        date        交易日（datetime64）
        open/high/low/close  后复权价格
        volume      成交量（原样保留，特征中只用相对量）
        vwap        后复权成交均价
        raw_close   未复权收盘价（用于计算真实涨跌幅/一字涨停判断）
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f'找不到数据文件: {path}')

    df = pd.read_csv(path, dtype={'symbol': str, '股票代码': str})
    cols = set(df.columns)

    if REQUIRED_TUSHARE_COLS.issubset(cols):
        out = pd.DataFrame()
        out['symbol_full'] = df['symbol'].astype(str).str.strip()
        out['symbol'] = out['symbol_full'].map(strip_symbol)
        out['date'] = _parse_dates(df['tradedate'])
        raw_open = pd.to_numeric(df['open'], errors='coerce')
        raw_high = pd.to_numeric(df['high'], errors='coerce')
        raw_low = pd.to_numeric(df['low'], errors='coerce')
        raw_close = pd.to_numeric(df['close'], errors='coerce')
        volume = pd.to_numeric(df['volume'], errors='coerce')
        amount = pd.to_numeric(df['amount'], errors='coerce') if 'amount' in cols else np.nan

        if 'adjclose' in cols:
            adj_close = pd.to_numeric(df['adjclose'], errors='coerce')
            factor = adj_close / raw_close.replace(0, np.nan)
            # 个别缺失复权价的行退化为未复权（factor=1）
            factor = factor.replace([np.inf, -np.inf], np.nan).fillna(1.0)
        else:
            factor = pd.Series(1.0, index=df.index)

        out['open'] = raw_open * factor
        out['high'] = raw_high * factor
        out['low'] = raw_low * factor
        out['close'] = raw_close * factor
        out['volume'] = volume
        out['amount'] = amount
        # Tushare: amount 单位千元，volume 单位手（1 手 = 100 股）
        # vwap(未复权, 元/股) = amount * 1000 / (volume * 100) = amount * 10 / volume
        vwap_raw = amount * 10.0 / volume.replace(0, np.nan)
        out['vwap'] = (vwap_raw * factor).fillna(out['close'])
        out['raw_close'] = raw_close

    elif REQUIRED_LEGACY_COLS.issubset(cols):
        out = pd.DataFrame()
        out['symbol_full'] = df['股票代码'].map(strip_symbol)
        out['symbol'] = out['symbol_full']
        out['date'] = _parse_dates(df['日期'])
        out['open'] = pd.to_numeric(df['开盘'], errors='coerce')
        out['high'] = pd.to_numeric(df['最高'], errors='coerce')
        out['low'] = pd.to_numeric(df['最低'], errors='coerce')
        out['close'] = pd.to_numeric(df['收盘'], errors='coerce')
        out['volume'] = pd.to_numeric(df['成交量'], errors='coerce')
        amount = pd.to_numeric(df['成交额'], errors='coerce') if '成交额' in cols else np.nan
        out['amount'] = amount
        # baostock: amount 单位元，volume 单位股
        vwap = amount / out['volume'].replace(0, np.nan)
        out['vwap'] = vwap.fillna(out['close'])
        out['raw_close'] = out['close']
    else:
        raise ValueError(
            f'无法识别的数据格式: {path}，列名为 {sorted(cols)}。'
            f'需要 Tushare 字段 {sorted(REQUIRED_TUSHARE_COLS)} 或 2026 中文字段 {sorted(REQUIRED_LEGACY_COLS)}'
        )

    out = out.dropna(subset=['symbol', 'date', 'open', 'close'])
    out = out[(out['open'] > 0) & (out['close'] > 0)]
    out = out.drop_duplicates(subset=['symbol', 'date'], keep='last')
    out = out.sort_values(['symbol', 'date']).reset_index(drop=True)
    return out[INTERNAL_COLS]


def build_label_table(df, horizon=5):
    """构建 T+1 开盘买入、T+horizon 开盘卖出的收益标签。

    返回 DataFrame[symbol, date, label]，其中 date 为决策日 T，
    label = open(T+horizon) / open(T+1) - 1（均为后复权开盘价）。
    """
    g = df.groupby('symbol', sort=False)
    out = df[['symbol', 'date']].copy()
    out['open_t1'] = g['open'].shift(-1)
    out['open_tH'] = g['open'].shift(-horizon)
    out['date_tH'] = g['date'].shift(-horizon)
    out = out.dropna(subset=['open_t1', 'open_tH'])
    out['label'] = out['open_tH'] / out['open_t1'] - 1.0

    # 自检：T 到 T+horizon 的日历跨度中位数应落在合理区间（5 个交易日 ≈ 7 自然日），防止位移写错
    span = (out['date_tH'] - out['date']).dt.days.median()
    if not (horizon <= span <= horizon + 6):
        raise ValueError(f'标签跨度异常: horizon={horizon}，但 T→T+horizon 日历跨度中位数为 {span} 天')

    return out[['symbol', 'date', 'label']].reset_index(drop=True)


def resolve_predict_data_path(train_path, test_path):
    """推理默认优先读 test.csv，不存在时回退到 train.csv。"""
    if test_path and os.path.exists(test_path):
        return test_path
    return train_path
