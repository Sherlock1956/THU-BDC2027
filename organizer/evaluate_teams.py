"""赛事方批量评测脚本：对多支队伍提交的 Docker 镜像统一重训、推理并排名。

对应 2027 赛题两阶段：
- A 阶段（--stage a）：用截至 2027-05-14 的数据完整运行一次（init → train → test），
  校验 output/result.csv 并计算单点收益率，用于复现核验；
- B 阶段（--stage b）：
    1) 挂载 2023-03-01 ~ 2026-06-01 数据，在容器内执行 init.sh + train.sh 统一重训（默认限时 8 小时）；
    2) `docker commit` 固化训练产物 model/；
    3) 对 20 个评测点（历史随机 10 点 + 未来 10 点）逐一挂载截至 T 日的数据执行 test.sh（默认单点限时 5 分钟）；
    4) 按 T+1 开盘买、T+5 开盘卖计算各点收益 R_k，汇总 NAV = Π(1+R_k) 与 Score = Mean/Std，生成排行榜。

强制约束：容器一律 `--network none`（断网）、限制内存与 CPU、超时自动 kill；
历史 10 个评测点对所有队伍固定同一组日期，保证公平；
已算过的评测点会记录在 <out>/<team>/detail.csv，支持未来 10 点随行情到达后增量续评。

用法示例：
    # B 阶段：评测 organizer/tars/ 下的全部队伍镜像（单卡评测用 --gpus device=0）
    python organizer/evaluate_teams.py --stage b \
        --tars-dir organizer/tars \
        --data /path/to/official_stock_data.csv \
        --gpus device=0

    # 先空跑检查将执行的评测点与命令（不需要 docker）
    python organizer/evaluate_teams.py --stage b --tars-dir organizer/tars \
        --data /path/to/official_stock_data.csv --dry-run
"""
import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'src'))

import config  # noqa: E402
from data_utils import load_price_data  # noqa: E402
from scorer import aggregate_b_stage, score_single_point, validate_result  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description='赛事方批量评测（Docker 统一重训 + 20 点推理排名）')
    ap.add_argument('--stage', required=True, choices=['a', 'b'], help='评测阶段：a=初筛单点复现，b=B阶段20点排名')
    ap.add_argument('--tars-dir', default=os.path.join(ROOT, 'organizer', 'tars'), help='存放队伍 .tar 镜像的目录')
    ap.add_argument('--tar-list', default=None, help='可选：只评测该文本文件中列出的 tar 文件名（每行一个）')
    ap.add_argument('--data', required=True, help='官方全量行情 CSV（Tushare 字段，用于切分训练/推理数据与算分）')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'organizer', 'results'), help='评测结果输出目录')

    # A 阶段参数
    ap.add_argument('--a-date', default='2027-05-14', help='A 阶段决策日')

    # B 阶段参数
    ap.add_argument('--train-start', default='2023-03-01', help='B 阶段训练数据起点')
    ap.add_argument('--train-end', default='2026-06-01', help='B 阶段训练数据截止日')
    ap.add_argument('--hist-start', default='2026-06-02', help='历史评测区间起点')
    ap.add_argument('--hist-end', default='2027-05-21', help='历史评测区间终点')
    ap.add_argument('--hist-n', type=int, default=10, help='历史随机抽样点数')
    ap.add_argument('--fut-start', default='2027-05-24', help='未来评测区间起点')
    ap.add_argument('--fut-end', default='2027-06-04', help='未来评测区间终点')
    ap.add_argument('--fut-n', type=int, default=10, help='未来评测点数（0 表示区间内全部交易日）')
    ap.add_argument('--seed', type=int, default=None,
                    help='历史 10 点抽样种子。不传时：若输出目录已有 eval_points.json 则复用其中记录的种子'
                         '（保证增量续评点评一致），否则现场随机生成一个未公开种子并记录存档')

    # 资源与超时
    ap.add_argument('--train-timeout', type=int, default=8 * 3600, help='训练超时（秒），默认 8 小时')
    ap.add_argument('--infer-timeout', type=int, default=300, help='单点推理超时（秒），默认 5 分钟')
    ap.add_argument('--memory', default='24g', help='容器内存上限（与代码规范一致，默认 24g）')
    ap.add_argument('--cpus', default='16', help='容器 CPU 上限')
    ap.add_argument('--gpus', default=None, help="可选：传给 docker --gpus 的值，单卡评测建议 'device=0'")

    ap.add_argument('--keep-images', action='store_true', help='评测结束后保留临时镜像（默认删除）')
    ap.add_argument('--dry-run', action='store_true', help='只打印评测点与将执行的命令，不实际调用 docker')
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Docker 辅助
# ---------------------------------------------------------------------------
def run_docker(cmd, timeout, log_path, dry_run=False):
    """执行 docker 命令，输出写入日志；超时返回 ('timeout', 耗时)。"""
    printable = ' '.join(cmd)
    if dry_run:
        print(f'    [dry-run] {printable}')
        return 'ok', 0.0
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, 'a', encoding='utf-8') as lf:
        lf.write(f'\n===== $ {printable}\n')
        lf.flush()
        try:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            return ('ok' if proc.returncode == 0 else f'exit_{proc.returncode}'), time.time() - t0
        except subprocess.TimeoutExpired:
            lf.write(f'\n[TIMEOUT] 超过 {timeout}s，强制终止容器\n')
            # 尽量清理可能残留的容器
            subprocess.run(['docker', 'ps', '-q', '--filter', f'ancestor={cmd[-2]}'],
                           capture_output=True, text=True)
            return 'timeout', time.time() - t0


def docker_load(tar_path, dry_run=False):
    """加载 tar 镜像并解析镜像名（如 bdc2027:latest）。"""
    cmd = ['docker', 'load', '-i', tar_path]
    if dry_run:
        print(f'    [dry-run] {" ".join(cmd)}')
        return 'dry_run_image:latest'
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = re.search(r'Loaded image(?: ID)?:\s*(\S+)', out)
    if not m:
        raise RuntimeError(f'无法从 docker load 输出解析镜像名: {out}')
    return m.group(1)


def docker_run_args(image, data_dir, out_dir, temp_dir, inner_cmd, args):
    """构造统一的容器运行参数：断网、限内存/CPU、挂载 data/output/temp。"""
    cmd = [
        'docker', 'run', '--rm',
        '--network', 'none',
        '--memory', str(args.memory),
        '--cpus', str(args.cpus),
        '-v', f'{os.path.abspath(data_dir)}:/app/data',
        '-v', f'{os.path.abspath(out_dir)}:/app/output',
        '-v', f'{os.path.abspath(temp_dir)}:/app/temp',
        '-w', '/app',
    ]
    if args.gpus:
        cmd += ['--gpus', args.gpus]
    cmd += [image, '/bin/bash', '-lc', inner_cmd]
    return cmd


# ---------------------------------------------------------------------------
# 数据切分与评测点
# ---------------------------------------------------------------------------
def write_truncated_csv(raw_df, date_col, end_date, out_path, start_date=None):
    """把原始官方 CSV 按日期截断后写出（保留原始列与格式，不做任何字段改动）。"""
    mask = raw_df['_dt'] <= pd.Timestamp(end_date)
    if start_date is not None:
        mask &= raw_df['_dt'] >= pd.Timestamp(start_date)
    sub = raw_df.loc[mask].drop(columns=['_dt'])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sub.to_csv(out_path, index=False)
    return len(sub)


def resolve_seed(args):
    """确定历史 10 点抽样种子：显式传入 > 复用已有 eval_points.json > 现场随机生成。

    公开仓库不设默认种子，避免选手提前推算出历史评测点并针对性过拟合。
    """
    if args.seed is not None:
        return int(args.seed), '命令行指定'
    points_path = os.path.join(args.out_dir, 'eval_points.json')
    if os.path.exists(points_path):
        try:
            with open(points_path, encoding='utf-8') as f:
                saved = json.load(f)
            if isinstance(saved, dict) and saved.get('seed') is not None:
                return int(saved['seed']), f'复用已有记录 ({points_path})'
        except Exception:
            pass
    return secrets.randbelow(2**31 - 1) + 1, '现场随机生成（未公开）'


def build_eval_points(prices, args, seed):
    """确定评测点列表：A 阶段为单日；B 阶段为历史随机 N 点 + 未来 M 点。"""
    all_days = [pd.Timestamp(d) for d in np.sort(prices['date'].unique())]
    if args.stage == 'a':
        return [('stage_a', pd.Timestamp(args.a_date))]

    rng = np.random.default_rng(seed)
    hist_pool = [d for d in all_days if pd.Timestamp(args.hist_start) <= d <= pd.Timestamp(args.hist_end)]
    if args.hist_n and args.hist_n < len(hist_pool):
        hist_days = sorted(rng.choice(hist_pool, size=args.hist_n, replace=False))
    else:
        hist_days = hist_pool
    fut_days = [d for d in all_days if pd.Timestamp(args.fut_start) <= d <= pd.Timestamp(args.fut_end)]
    if args.fut_n and args.fut_n < len(fut_days):
        fut_days = fut_days[:args.fut_n]
    return [('hist', pd.Timestamp(d)) for d in hist_days] + [('fut', pd.Timestamp(d)) for d in fut_days]


def last_scorable_day(prices, horizon):
    """数据中能够算满 T+horizon 收益的最晚决策日。"""
    counts = prices.groupby('symbol')['date'].apply(lambda s: s.sort_values().tolist())
    max_T = None
    for dates in counts:
        if len(dates) > horizon:
            cand = dates[-1 - horizon]
            max_T = cand if max_T is None or cand > max_T else max_T
    return max_T


# ---------------------------------------------------------------------------
# 单支队伍评测
# ---------------------------------------------------------------------------
def evaluate_team(tar_path, raw_df, prices, eval_points, args):
    team = os.path.splitext(os.path.basename(tar_path))[0]
    team_dir = os.path.join(args.out_dir, team)
    log_path = os.path.join(team_dir, 'docker.log')
    detail_path = os.path.join(team_dir, 'detail.csv')
    os.makedirs(team_dir, exist_ok=True)
    print(f'\n========== 队伍: {team} ==========')

    record = {'team': team, 'status': 'ok', 'note': ''}
    image = trained_image = None
    try:
        image = docker_load(tar_path, args.dry_run)
        print(f'  镜像: {image}')

        # A 阶段：一次完整运行（init + train + test）
        if args.stage == 'a':
            d_date = eval_points[0][1]
            ddir = os.path.join(team_dir, 'data_a')
            odir = os.path.join(team_dir, 'output_a')
            tdir = os.path.join(team_dir, 'temp_a')
            for p in (odir, tdir):
                shutil.rmtree(p, ignore_errors=True)
                os.makedirs(p, exist_ok=True)
            write_truncated_csv(raw_df, None, d_date, os.path.join(ddir, 'test.csv'), args.train_start)
            cmd = docker_run_args(image, ddir, odir, tdir, '/bin/bash /app/run.sh', args)
            st, el = run_docker(cmd, args.train_timeout + args.infer_timeout, log_path, args.dry_run)
            record['train_sec'] = round(el, 1)
            if st != 'ok':
                record['status'], record['note'] = 'failed', f'容器运行失败: {st}'
                return record, pd.DataFrame()
            if args.dry_run:
                return record, pd.DataFrame()
            pred = pd.read_csv(os.path.join(odir, 'result.csv'), dtype={'stock_id': str})
            validate_result(pred)
            ret, _ = score_single_point(pred, prices, d_date, horizon=config.HOLD_HORIZON)
            detail = pd.DataFrame([{'tag': 'stage_a', 'date': str(d_date.date()),
                                    'stocks': ','.join(pred['stock_id'].astype(str)), 'return': ret}])
            detail.to_csv(detail_path, index=False)
            record.update({'NAV': 1.0 + ret, 'mean': ret, 'n_points': 1})
            print(f'  A 阶段单点收益率: {ret * 100:+.3f}%')
            return record, detail

        # B 阶段 1) 统一重训（不用 --rm，训练完 docker commit 保留 model/）
        train_dir = os.path.join(team_dir, 'data_train')
        odir = os.path.join(team_dir, 'output')
        tdir = os.path.join(team_dir, 'temp')
        os.makedirs(odir, exist_ok=True)
        os.makedirs(tdir, exist_ok=True)
        n_rows = write_truncated_csv(raw_df, None, args.train_end,
                                     os.path.join(train_dir, 'train.csv'), args.train_start)
        print(f'  [1/3] 统一重训（{args.train_start} ~ {args.train_end}，{n_rows:,} 行）...')
        cname = f'bdc2027_train_{re.sub(r"[^A-Za-z0-9_.-]", "_", team)}'
        train_cmd = [
            'docker', 'run', '--name', cname, '--network', 'none',
            '--memory', str(args.memory), '--cpus', str(args.cpus),
            '-v', f'{os.path.abspath(train_dir)}:/app/data',
            '-v', f'{os.path.abspath(odir)}:/app/output',
            '-v', f'{os.path.abspath(tdir)}:/app/temp',
            '-w', '/app',
        ]
        if args.gpus:
            train_cmd += ['--gpus', args.gpus]
        train_cmd += [image, '/bin/bash', '-lc', '/bin/bash /app/init.sh && /bin/bash /app/train.sh']
        st, el = run_docker(train_cmd, args.train_timeout, log_path, args.dry_run)
        record['train_sec'] = round(el, 1)
        if st == 'timeout' and not args.dry_run:
            subprocess.run(['docker', 'kill', cname], capture_output=True)
        if st != 'ok':
            if not args.dry_run:
                subprocess.run(['docker', 'rm', '-f', cname], capture_output=True)
            record['status'], record['note'] = 'failed', f'训练失败: {st}'
            return record, pd.DataFrame()

        trained_image = f'bdc2027_trained_{re.sub(r"[^A-Za-z0-9_.-]", "_", team).lower()}:latest'
        if not args.dry_run:
            subprocess.run(['docker', 'commit', cname, trained_image], check=True, capture_output=True)
            subprocess.run(['docker', 'rm', '-f', cname], capture_output=True)
        print(f'        训练完成，用时 {el:.1f}s，已固化为 {trained_image}')

        # B 阶段 2) 20 个评测点逐一推理（支持断点续评）
        done = {}
        if os.path.exists(detail_path):
            prev = pd.read_csv(detail_path)
            done = {r['date']: r for _, r in prev.iterrows() if pd.notna(r.get('return'))}
        rows = list(done.values())
        max_ok_T = last_scorable_day(prices, config.HOLD_HORIZON)
        print(f'  [2/3] 逐点评测（共 {len(eval_points)} 点，已完成 {len(done)} 点）...')

        for tag, d in eval_points:
            d_str = str(d.date())
            if d_str in done:
                continue
            if max_ok_T is not None and d > max_ok_T:
                print(f'        [{tag}] {d_str} 的 T+{config.HOLD_HORIZON} 行情尚未齐备，留待下次续评')
                continue
            pdir = os.path.join(team_dir, 'data_eval', d_str)
            podir = os.path.join(team_dir, 'output_eval', d_str)
            ptdir = os.path.join(team_dir, 'temp_eval', d_str)
            for p in (podir, ptdir):
                shutil.rmtree(p, ignore_errors=True)
                os.makedirs(p, exist_ok=True)
            write_truncated_csv(raw_df, None, d, os.path.join(pdir, 'test.csv'), args.train_start)
            cmd = docker_run_args(trained_image, pdir, podir, ptdir, '/bin/bash /app/test.sh', args)
            st, el = run_docker(cmd, args.infer_timeout, log_path, args.dry_run)
            if args.dry_run:
                continue
            if st != 'ok':
                rows.append({'tag': tag, 'date': d_str, 'stocks': '', 'return': np.nan,
                             'infer_sec': round(el, 1), 'error': f'推理失败: {st}'})
                print(f'        [{tag}] {d_str} 推理失败: {st}')
                continue
            res_csv = os.path.join(podir, 'result.csv')
            try:
                pred = pd.read_csv(res_csv, dtype={'stock_id': str})
                validate_result(pred)
                ret, _ = score_single_point(pred, prices, d, horizon=config.HOLD_HORIZON)
                rows.append({'tag': tag, 'date': d_str,
                             'stocks': ','.join(pred['stock_id'].astype(str)),
                             'weights': ','.join(pred['weight'].astype(str)),
                             'return': ret, 'infer_sec': round(el, 1), 'error': ''})
                print(f'        [{tag}] {d_str}  R={ret * 100:+.3f}%  ({el:.1f}s)')
            except Exception as e:
                rows.append({'tag': tag, 'date': d_str, 'stocks': '', 'return': np.nan,
                             'infer_sec': round(el, 1), 'error': f'结果非法: {e}'})
                print(f'        [{tag}] {d_str} 结果非法: {e}')
            pd.DataFrame(rows).to_csv(detail_path, index=False)

        if args.dry_run:
            return record, pd.DataFrame()

        # B 阶段 3) 汇总
        detail = pd.DataFrame(rows)
        detail.to_csv(detail_path, index=False)
        summary = aggregate_b_stage(detail['return'].tolist() if not detail.empty else [])
        n_err = int(detail['error'].astype(str).ne('').sum()) if 'error' in detail else 0
        record.update(summary)
        record['n_error_points'] = n_err
        record['infer_sec_max'] = float(detail['infer_sec'].max()) if 'infer_sec' in detail and not detail.empty else np.nan
        if summary['n_points'] < len(eval_points):
            record['note'] = f'已评 {summary["n_points"]}/{len(eval_points)} 点（其余待行情到达后续评）'
        print(f'  [3/3] NAV={summary["NAV"]:.6f}  Score={summary["Score"]:.4f}  '
              f'有效点={summary["n_points"]}/{len(eval_points)}')
        return record, detail

    except Exception as e:
        record['status'], record['note'] = 'failed', str(e)
        print(f'  [ERROR] {e}')
        return record, pd.DataFrame()
    finally:
        if not args.keep_images and not args.dry_run:
            for img in (trained_image, image):
                if img:
                    subprocess.run(['docker', 'rmi', '-f', img], capture_output=True)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.tar_list:
        with open(args.tar_list, encoding='utf-8') as f:
            tars = [os.path.join(args.tars_dir, line.strip()) for line in f if line.strip()]
    else:
        tars = sorted(os.path.join(args.tars_dir, f) for f in os.listdir(args.tars_dir) if f.endswith('.tar')) \
            if os.path.isdir(args.tars_dir) else []
    if not tars:
        raise SystemExit(f'未找到任何 .tar 镜像，请检查 --tars-dir ({args.tars_dir}) 或 --tar-list')

    print(f'读取官方数据: {args.data}')
    raw_df = pd.read_csv(args.data, dtype={'symbol': str, 'tradedate': str, '股票代码': str})
    if 'tradedate' in raw_df.columns:
        raw_df['_dt'] = pd.to_datetime(raw_df['tradedate'], format='%Y%m%d', errors='coerce')
        raw_df.loc[raw_df['_dt'].isna(), '_dt'] = pd.to_datetime(raw_df.loc[raw_df['_dt'].isna(), 'tradedate'], errors='coerce')
    else:
        raw_df['_dt'] = pd.to_datetime(raw_df['日期'], errors='coerce')

    prices = load_price_data(args.data)
    seed, seed_src = (None, '-') if args.stage == 'a' else resolve_seed(args)
    eval_points = build_eval_points(prices, args, seed)
    if args.stage == 'b':
        print(f'历史评测点抽样种子: {seed}（{seed_src}）')
    print(f'待评队伍 {len(tars)} 支，评测点 {len(eval_points)} 个:')
    print('  ' + ', '.join(f'{t}:{d.date()}' for t, d in eval_points))
    with open(os.path.join(args.out_dir, 'eval_points.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'stage': args.stage,
            'seed': seed,
            'seed_source': seed_src,
            'hist_range': [args.hist_start, args.hist_end],
            'fut_range': [args.fut_start, args.fut_end],
            'points': [{'tag': t, 'date': str(d.date())} for t, d in eval_points],
        }, f, ensure_ascii=False, indent=2)

    records = []
    for tar in tars:
        rec, _ = evaluate_team(tar, raw_df, prices, eval_points, args)
        records.append(rec)
        board = pd.DataFrame(records)
        if 'NAV' in board.columns:
            board = board.sort_values(['NAV', 'Score'], ascending=[False, False], na_position='last')
        board.to_csv(os.path.join(args.out_dir, f'leaderboard_stage_{args.stage}.csv'), index=False)

    print('\n================ 排行榜 ================')
    board = pd.DataFrame(records)
    if 'NAV' in board.columns:
        board = board.sort_values(['NAV', 'Score'], ascending=[False, False], na_position='last')
    show = [c for c in ['team', 'status', 'NAV', 'Score', 'mean', 'win_rate', 'n_points',
                        'n_error_points', 'train_sec', 'infer_sec_max', 'note'] if c in board.columns]
    print(board[show].to_string(index=False))
    print(f'\n结果已保存: {os.path.join(args.out_dir, f"leaderboard_stage_{args.stage}.csv")}')


if __name__ == '__main__':
    main()
