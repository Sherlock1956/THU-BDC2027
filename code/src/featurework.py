"""特征工程：158 个 Alpha 因子 + 39 个技术指标 + 8 个超跌反转因子，共 205 维。

输入为单只股票按日期升序排列的后复权行情（见 data_utils.load_price_data），
所有因子均为后视计算（只使用 T 日及以前的数据），不含任何未来信息。

- 158 Alpha 因子与 39 技术指标沿用 THU-BDC2026 官方 baseline 的定义；
- 8 个超跌反转因子（dd_10/20/30、bias_10/20、down_days_10/20、ret_80）来自
  2026 年决赛获奖队伍的共同思路（中期趋势未破坏 + 短期超跌 → 反弹概率更高）。
"""
import multiprocessing as mp

import numpy as np
import pandas as pd

FEATURES_39 = [
    'sma_5', 'sma_20', 'ema_12', 'ema_26', 'rsi', 'macd', 'macd_signal',
    'volume_change', 'obv', 'volume_ma_5', 'volume_ma_20', 'volume_ratio',
    'kdj_k', 'kdj_d', 'kdj_j', 'boll_mid', 'boll_std', 'atr_14', 'ema_60',
    'volatility_10', 'volatility_20', 'return_1', 'return_5', 'return_10',
    'high_low_spread', 'open_close_spread', 'high_close_spread', 'low_close_spread',
]

REVERSAL_FEATURES = [
    'dd_10', 'dd_20', 'dd_30', 'bias_10', 'bias_20',
    'down_days_10', 'down_days_20', 'ret_80',
]

WINDOWS = [5, 10, 20, 30, 60]

# 除工程因子外，同时保留原始量价与常用衍生列（与 2026 冠军方案一致；
# 2027 官方数据不含换手率，故不纳入）。价格均为后复权口径，保证训练与推理量纲一致。
RAW_FEATURES = ['open', 'high', 'low', 'close', 'volume', 'amount', 'amplitude', 'change', 'pct_change']


def _clean(df):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0.0, inplace=True)
    return df


def compute_alpha_158(df):
    """158 个 Alpha 因子（基于后复权 OHLC、成交量与成交均价）。"""
    import talib

    df = df.copy()
    open_ = df['open'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    close = df['close'].astype(float)
    volume = df['volume'].astype(float)
    vwap = df['vwap'].astype(float)

    features = []
    names = []

    # 1. K 线形态（9）
    oc_max = pd.concat([open_, close], axis=1).max(axis=1)
    oc_min = pd.concat([open_, close], axis=1).min(axis=1)
    features.extend([
        (close - open_) / (open_ + 1e-12),
        (high - low) / (open_ + 1e-12),
        (close - open_) / (high - low + 1e-12),
        (high - oc_max) / (open_ + 1e-12),
        (high - oc_max) / (high - low + 1e-12),
        (oc_min - low) / (open_ + 1e-12),
        (oc_min - low) / (high - low + 1e-12),
        (2 * close - high - low) / (open_ + 1e-12),
        (2 * close - high - low) / (high - low + 1e-12),
    ])
    names.extend(['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2'])

    # 2. 价格相对位置（4）
    features.extend([
        open_ / (close + 1e-12),
        high / (close + 1e-12),
        low / (close + 1e-12),
        vwap / (close + 1e-12),
    ])
    names.extend(['OPEN0', 'HIGH0', 'LOW0', 'VWAP0'])

    # 3. 价格变化（5）
    for w in WINDOWS:
        features.append(close.shift(w) / (close + 1e-12))
        names.append(f'ROC{w}')

    # 4. 均线（5）
    for w in WINDOWS:
        features.append(talib.SMA(close, timeperiod=w) / (close + 1e-12))
        names.append(f'MA{w}')

    # 5. 标准差（5）
    for w in WINDOWS:
        features.append(talib.STDDEV(close, timeperiod=w) / (close + 1e-12))
        names.append(f'STD{w}')

    # 6. 线性回归（15）
    for w in WINDOWS:
        slope = talib.LINEARREG_SLOPE(close, timeperiod=w)
        features.append(slope / (close + 1e-12))
        names.append(f'BETA{w}')

        # 历史不足 w 日（次新股）时 rolling 相关无法计算，置 NaN 后统一填 0
        if len(close) >= w:
            t = pd.Series(range(w), index=close.index[:w])
            rsquare = close.rolling(w).corr(t) ** 2
        else:
            rsquare = pd.Series(np.nan, index=close.index)
        features.append(rsquare)
        names.append(f'RSQR{w}')

        intercept = talib.LINEARREG_INTERCEPT(close, timeperiod=w)
        resi = close - (slope * (w - 1) + intercept)
        features.append(resi / (close + 1e-12))
        names.append(f'RESI{w}')

    # 7. 区间极值（10）
    for w in WINDOWS:
        features.append(talib.MAX(high, timeperiod=w) / (close + 1e-12))
        names.append(f'MAX{w}')
    for w in WINDOWS:
        features.append(talib.MIN(low, timeperiod=w) / (close + 1e-12))
        names.append(f'MIN{w}')

    # 8. 分位数（10）
    for w in WINDOWS:
        features.append(close.rolling(w).quantile(0.8) / (close + 1e-12))
        names.append(f'QTLU{w}')
    for w in WINDOWS:
        features.append(close.rolling(w).quantile(0.2) / (close + 1e-12))
        names.append(f'QTLD{w}')

    # 9. 时序排名（5）
    for w in WINDOWS:
        features.append(close.rolling(w).rank(pct=True))
        names.append(f'RANK{w}')

    # 10. 随机指标 RSV（5）
    for w in WINDOWS:
        min_low = low.rolling(w).min()
        max_high = high.rolling(w).max()
        features.append((close - min_low) / (max_high - min_low + 1e-12))
        names.append(f'RSV{w}')

    # 11. 极值出现位置（15）
    for w in WINDOWS:
        features.append(high.rolling(w).apply(np.argmax, raw=True) / w)
        names.append(f'IMAX{w}')
    for w in WINDOWS:
        features.append(low.rolling(w).apply(np.argmin, raw=True) / w)
        names.append(f'IMIN{w}')
    for w in WINDOWS:
        imax = high.rolling(w).apply(np.argmax, raw=True)
        imin = low.rolling(w).apply(np.argmin, raw=True)
        features.append((imax - imin) / w)
        names.append(f'IMXD{w}')

    # 12. 量价相关性（10）
    log_volume = np.log(volume + 1)
    for w in WINDOWS:
        features.append(talib.CORREL(close, log_volume, timeperiod=w))
        names.append(f'CORR{w}')
    close_ret = close / close.shift(1)
    volume_ret = volume / (volume.shift(1) + 1e-12)
    log_volume_ret = np.log(volume_ret + 1)
    corr_df = pd.concat([close_ret, log_volume_ret], axis=1).fillna(0)
    for w in WINDOWS:
        features.append(talib.CORREL(corr_df.iloc[:, 0], corr_df.iloc[:, 1], timeperiod=w))
        names.append(f'CORD{w}')

    # 13. 涨跌天数占比（15）
    up_flag = (close > close.shift(1))
    down_flag = (close < close.shift(1))
    for w in WINDOWS:
        features.append(up_flag.rolling(w).mean())
        names.append(f'CNTP{w}')
    for w in WINDOWS:
        features.append(down_flag.rolling(w).mean())
        names.append(f'CNTN{w}')
    for w in WINDOWS:
        features.append(up_flag.rolling(w).mean() - down_flag.rolling(w).mean())
        names.append(f'CNTD{w}')

    # 14. 涨跌幅度占比（15）
    diff_abs = (close - close.shift(1)).abs()
    diff_up = (close - close.shift(1)).clip(lower=0)
    diff_down = -(close - close.shift(1)).clip(upper=0)
    for w in WINDOWS:
        features.append(diff_up.rolling(w).sum() / (diff_abs.rolling(w).sum() + 1e-12))
        names.append(f'SUMP{w}')
    for w in WINDOWS:
        features.append(diff_down.rolling(w).sum() / (diff_abs.rolling(w).sum() + 1e-12))
        names.append(f'SUMN{w}')
    for w in WINDOWS:
        features.append((diff_up.rolling(w).sum() - diff_down.rolling(w).sum())
                        / (diff_abs.rolling(w).sum() + 1e-12))
        names.append(f'SUMD{w}')

    # 15. 成交量均值与标准差（10）
    for w in WINDOWS:
        features.append(talib.SMA(volume, timeperiod=w) / (volume + 1e-12))
        names.append(f'VMA{w}')
    for w in WINDOWS:
        features.append(talib.STDDEV(volume, timeperiod=w) / (volume + 1e-12))
        names.append(f'VSTD{w}')

    # 16. 量加权收益波动（5）
    vol_weighted_ret = (close / close.shift(1) - 1).abs() * volume
    for w in WINDOWS:
        features.append(vol_weighted_ret.rolling(w).std()
                        / (vol_weighted_ret.rolling(w).mean() + 1e-12))
        names.append(f'WVMA{w}')

    # 17. 成交量变化占比（15）
    vdiff_abs = (volume - volume.shift(1)).abs()
    vdiff_up = (volume - volume.shift(1)).clip(lower=0)
    vdiff_down = -(volume - volume.shift(1)).clip(upper=0)
    for w in WINDOWS:
        features.append(vdiff_up.rolling(w).sum() / (vdiff_abs.rolling(w).sum() + 1e-12))
        names.append(f'VSUMP{w}')
    for w in WINDOWS:
        features.append(vdiff_down.rolling(w).sum() / (vdiff_abs.rolling(w).sum() + 1e-12))
        names.append(f'VSUMN{w}')
    for w in WINDOWS:
        features.append((vdiff_up.rolling(w).sum() - vdiff_down.rolling(w).sum())
                        / (vdiff_abs.rolling(w).sum() + 1e-12))
        names.append(f'VSUMD{w}')

    feature_df = pd.concat(features, axis=1)
    feature_df.columns = names
    return feature_df


def compute_tech_39(df):
    """技术指标集（沿用 2026 baseline 的 39 特征方案，实际输出 28 列）。"""
    import talib

    open_ = df['open'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    close = df['close'].astype(float)
    volume = df['volume'].astype(float)

    out = pd.DataFrame(index=df.index)
    out['sma_5'] = talib.SMA(close, timeperiod=5)
    out['sma_20'] = talib.SMA(close, timeperiod=20)
    out['ema_12'] = talib.EMA(close, timeperiod=12)
    out['ema_26'] = talib.EMA(close, timeperiod=26)
    out['ema_60'] = talib.EMA(close, timeperiod=60)

    macd_line, macd_signal_line, _ = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    out['macd'] = macd_line
    out['macd_signal'] = macd_signal_line

    out['rsi'] = talib.RSI(close, timeperiod=14)
    out['kdj_k'], out['kdj_d'] = talib.STOCH(high, low, close, fastk_period=9, slowk_period=3, slowd_period=3)
    out['kdj_j'] = 3 * out['kdj_k'] - 2 * out['kdj_d']

    boll_mid, boll_upper, _ = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
    out['boll_mid'] = boll_mid
    out['boll_std'] = (boll_upper - boll_mid) / 2

    out['atr_14'] = talib.ATR(high, low, close, timeperiod=14)
    out['obv'] = talib.OBV(close, volume)

    out['volume_change'] = volume.pct_change()
    out['volume_ma_5'] = talib.SMA(volume, timeperiod=5)
    out['volume_ma_20'] = talib.SMA(volume, timeperiod=20)
    out['volume_ratio'] = out['volume_ma_5'] / out['volume_ma_20']

    out['return_1'] = close.pct_change(1)
    out['return_5'] = close.pct_change(5)
    out['return_10'] = close.pct_change(10)
    out['volatility_10'] = out['return_1'].rolling(10).std()
    out['volatility_20'] = out['return_1'].rolling(20).std()

    out['high_low_spread'] = high - low
    out['open_close_spread'] = open_ - close
    out['high_close_spread'] = high - close
    out['low_close_spread'] = low - close
    return out


def compute_reversal_8(df):
    """8 个超跌反转因子：回撤、乖离率、下跌天数占比、80 日中期趋势。"""
    close = df['close'].astype(float)
    high = df['high'].astype(float)
    out = pd.DataFrame(index=df.index)
    for w in (10, 20, 30):
        out[f'dd_{w}'] = close / high.rolling(w).max() - 1.0
    for w in (10, 20):
        out[f'bias_{w}'] = close / close.rolling(w).mean() - 1.0
        out[f'down_days_{w}'] = (close < close.shift(1)).astype(float).rolling(w).mean()
    out['ret_80'] = close / close.shift(80) - 1.0
    return out


def compute_raw_features(df):
    """原始量价（后复权）与振幅/涨跌额/涨跌幅三个衍生列。"""
    open_ = df['open'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    close = df['close'].astype(float)
    prev_close = close.shift(1)

    out = pd.DataFrame(index=df.index)
    out['open'] = open_
    out['high'] = high
    out['low'] = low
    out['close'] = close
    out['volume'] = df['volume'].astype(float)
    out['amount'] = df['amount'].astype(float) if 'amount' in df.columns else np.nan
    out['amplitude'] = (high - low) / prev_close * 100.0
    out['change'] = close - prev_close
    out['pct_change'] = (close - prev_close) / prev_close * 100.0
    return out


def engineer_single_stock(group):
    """对单只股票计算全部特征，返回 [symbol, date, 特征...]（float32）。"""
    g = group.sort_values('date').reset_index(drop=True)
    fraw = compute_raw_features(g)
    f158 = compute_alpha_158(g)
    f39 = compute_tech_39(g)
    frev = compute_reversal_8(g)

    feats = pd.concat([fraw, f158, f39, frev], axis=1)
    feats = feats.loc[:, ~feats.columns.duplicated()]
    feats = _clean(feats).astype(np.float32)
    feats.insert(0, 'date', g['date'].values)
    feats.insert(0, 'symbol', g['symbol'].values)
    return feats


def build_feature_table(df, n_processes=1):
    """对全市场逐股票计算特征，返回按 [date, symbol] 排序的特征表。"""
    df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
    groups = [g for _, g in df.groupby('symbol', sort=False)]
    if n_processes and n_processes > 1 and len(groups) > 1:
        with mp.get_context('spawn').Pool(processes=min(n_processes, len(groups))) as pool:
            parts = pool.map(engineer_single_stock, groups, chunksize=max(1, len(groups) // (n_processes * 4)))
    else:
        parts = [engineer_single_stock(g) for g in groups]
    del groups
    out = pd.concat(parts, ignore_index=True, copy=False)
    del parts
    out['date'] = pd.to_datetime(out['date'])
    # 必须固定行顺序：LightGBM 的 bagging 按行号抽样，行序变化会改变训练结果
    return out.sort_values(['date', 'symbol']).reset_index(drop=True)


def get_feature_columns(feat_df):
    return [c for c in feat_df.columns if c not in ('symbol', 'date')]
