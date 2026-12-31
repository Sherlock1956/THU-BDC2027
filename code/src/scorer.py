"""官方口径评分器：校验 result.csv 合法性，计算单点收益率与 B 阶段 20 点 NAV / 夏普。

赛题口径：
- 单点收益：T+1 开盘买入、T+5 开盘卖出，R = Σ w_i × (open_{i,T+5} - open_{i,T+1}) / open_{i,T+1}
  权重之和不足 1 的部分视为持有现金，收益率为 0；
- B 阶段排名：NAV = Π(1 + R_k)（20 个评测点连乘），从大到小排序；
  NAV 相同时按 Score = Mean(R) / Std(R) 从大到小排序。
"""
import numpy as np
import pandas as pd

from data_utils import load_price_data, strip_symbol


def validate_result(pred_df):
    """校验预测文件格式：表头 stock_id,weight；<=5 只不重复股票；权重 >=0 且总和 <=1。"""
    cols = {c.strip().lower(): c for c in pred_df.columns}
    if 'stock_id' not in cols or 'weight' not in cols:
        raise ValueError('result.csv 必须包含表头 stock_id,weight')
    out = pred_df[[cols['stock_id'], cols['weight']]].copy()
    out.columns = ['stock_id', 'weight']
    out['stock_id'] = out['stock_id'].map(strip_symbol)
    out['weight'] = pd.to_numeric(out['weight'], errors='coerce')

    if out['weight'].isna().any():
        raise ValueError('存在无法解析的权重值')
    if len(out) > 5:
        raise ValueError(f'最多只能选择 5 只股票，当前 {len(out)} 只')
    if out['stock_id'].duplicated().any():
        raise ValueError('存在重复的股票代码')
    if (out['weight'] < 0).any():
        raise ValueError('权重不能为负')
    total = float(out['weight'].sum())
    if total > 1.0 + 1e-6:
        raise ValueError(f'权重之和不能超过 1，当前为 {total}')
    return out


def score_single_point(pred_df, price_df, decision_date, horizon=5):
    """计算单个决策日 T 的组合收益率（使用后复权开盘价）。"""
    pred = validate_result(pred_df)
    decision_date = pd.Timestamp(decision_date)
    rows = []
    for _, r in pred.iterrows():
        sub = price_df[(price_df['symbol'] == r['stock_id']) & (price_df['date'] > decision_date)]
        sub = sub.sort_values('date')
        if len(sub) < horizon:
            rows.append({'stock_id': r['stock_id'], 'weight': r['weight'], 'ret': np.nan,
                         'note': f'T+{horizon} 行情不足（仅 {len(sub)} 天）'})
            continue
        buy = sub.iloc[0]['open']
        sell = sub.iloc[horizon - 1]['open']
        rows.append({'stock_id': r['stock_id'], 'weight': r['weight'], 'ret': sell / buy - 1.0,
                     'buy_date': str(sub.iloc[0]['date'].date()),
                     'sell_date': str(sub.iloc[horizon - 1]['date'].date())})
    detail = pd.DataFrame(rows)
    valid = detail.dropna(subset=['ret'])
    port_ret = float((valid['weight'] * valid['ret']).sum()) if not valid.empty else np.nan
    return port_ret, detail


def aggregate_b_stage(returns):
    """由多个评测点的组合收益率计算 B 阶段指标 NAV 与 Score（夏普）。"""
    r = np.asarray([x for x in returns if pd.notna(x)], dtype=float)
    if len(r) == 0:
        return {'n_points': 0, 'NAV': np.nan, 'Score': np.nan, 'mean': np.nan, 'std': np.nan}
    nav = float(np.prod(1.0 + r))
    mean = float(np.mean(r))
    std = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    score = mean / std if std > 0 else np.inf
    return {
        'n_points': int(len(r)),
        'NAV': nav,
        'Score': float(score),
        'mean': mean,
        'std': std,
        'win_rate': float((r > 0).mean()),
    }


def load_prices(path):
    return load_price_data(path)
