"""Independent, paired two-arm TSP400 confirmation of the static near-neighbor rule."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import near_neighbor_switch as runner
import numpy as np
import torch

HERE = runner.HERE
OUT = runner.OUT.parent / '20261203_全程B达标速度独立复验'
PLAN = OUT / 'protocol.json'
DATA = OUT / 'cases.npz'
DESIGN = HERE / '实验流程设计_全程B达标速度独立复验_20261203.txt'
ARMS = ('A', 'B')
TOTAL = 192
CAP, CUTS = runner.CAP, runner.CUTS
base = runner.base
read, write, sha = runner.read, runner.write, runner.sha
save_block, load_block = runner.save_block, runner.load_block


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(runner.PLAN)
    base.timing.verify(old)
    assert old['deadlines'] == CUTS and old['neighbors'] == 12 and old['far_multiplier'] == .5
    generated = base.timing.datasets(DATA, {'speed_smoke': 1, 'speed_test': 12}, 7526120300)
    cases = generated['speed_test']
    smoke = generated['speed_smoke'][0]
    rng = random.Random(1826120301)
    with np.load(DATA, allow_pickle=False) as data:
        hashes = {key: base.fingerprint(data[key]) for key in data.files}
    assert len(set(hashes.values())) == len(hashes) == 52
    previous_data = [base.DATA, runner.DATA, *sorted((HERE / 'runs').rglob('*.npz'))]
    new_hashes = set(hashes.values())
    for path in previous_data:
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    array = archive[name]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in new_hashes
                                   for p in array.reshape(-1, 400, 2)), path
    for i, case in enumerate([*cases, smoke]):
        case['coordinate_seed'] = case.pop('seed') + 3000000000
        case['coordinate_sha256'] = hashes[case['id']]
        seeds = [1836120300 + 17*i + j for j in range(4)]
        a_first = rng.sample(seeds, 2)
        case['blocks'] = [{'seed': seed, 'order': list(ARMS if seed in a_first else ARMS[::-1])}
                          for seed in seeds]
    rng.shuffle(cases)
    locked = [*map(Path, old['files']), runner.PLAN, runner.DATA, Path(__file__), DESIGN, DATA]
    plan = {
        'files': {str(p): sha(p) for p in locked},
        'cases': cases, 'smoke': smoke, 'deduplicated_against': list(map(str, previous_data)),
        'references': old['references'], 'map_and_order_rng': 1826120301,
        'bootstrap_seed': 1826120333, 'bootstrap_draws': 20000, 'seeds_per_map': 4,
        'metrics': 'R = mean T_B / mean T_A (including misses); Q,F,H are B minus A',
        'thresholds': {'R': .90, 'Q': .25, 'F': .25, 'H': -.05}, 'tail': .0125,
        'api_calls': 0,
        'failure_policy': 'Missing Q/F yields unavailable paired contrast. Algorithm failures prevent pass.',
        **{key: old[key] for key in ('neighbors', 'far_multiplier', 'ants', 'deadlines', 'cpu_limit',
                                     'attempt_limit', 'baseline_iterations', 'target_iterations',
                                     'target_seed_offset', 'versions')},
    }
    write(PLAN, plan)
    return plan


def check_pause():
    if (OUT / 'STOP').exists():
        raise InterruptedError('stop_requested')
    if base.monitor.dd2_running():
        raise InterruptedError('DD2')


def reference(folder, case, seed, points, models, solve, aco, plan):
    path = folder / 'references' / f'{case["id"]}_{seed}.json'
    identity = {'map': case['id'], 'seed': seed, 'distribution': case['dist'],
                'coordinate_sha256': case['coordinate_sha256'], 'protocol_sha256': sha(PLAN)}
    if path.exists():
        row = load_block(path, identity)
    else:
        check_pause()
        baseline = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        target = solve(points, seed + plan['target_seed_offset'], models['SO_05'], aco,
                       max_iterations=plan['target_iterations'])
        row = {'identity': identity, 'baseline': baseline['trace'][-1]['objective'],
               'target': target['trace'][-1]['objective']}
        assert all(math.isfinite(row[key]) and row[key] > 0 for key in ('baseline', 'target'))
        save_block(path, row)
    return row, {**identity, 'reference_sha256': sha(path)}


def validated_pair(row, order):
    if row['reason'] is not None or set(row['records']) != set(ARMS) or row['order'] != order:
        raise RuntimeError(f'Invalid saved pair: {row["identity"]}')
    return row


def measure(folder, case, block, archive, models, solve, aco, plan, acceptance_pause=False):
    seed, order = block['seed'], block['order']
    points = archive[case['id']]
    assert base.fingerprint(points) == case['coordinate_sha256']
    ref, identity = reference(folder, case, seed, points, models, solve, aco, plan)
    stem = f'{case["id"]}_{seed}'
    final = folder / 'raw' / f'{stem}.json'
    if final.exists():
        return validated_pair(load_block(final, identity), order)
    for attempt in range(plan['attempt_limit']):
        check_pause()
        path = folder / 'attempts' / f'{stem}_{attempt:02}.json'
        if path.exists():
            row = load_block(path, identity)
            if row['reason'] is None:
                break
            continue
        row = {'identity': identity, 'attempt': attempt, 'order': order, 'reference': ref,
               'records': {}, 'reason': 'incomplete'}
        save_block(path, row)
        for arm in order:
            try:
                check_pause()
            except InterruptedError as exc:
                row['reason'] = str(exc)
                break
            start_ticks = base.monitor.ticks()
            start = time.perf_counter()
            try:
                result = runner.timed(points, seed, models[base.REFERENCE], aco, arm, ref, plan)
            except (ValueError, RuntimeError) as exc:
                result = {'failure': True, 'error': repr(exc), 'gap': dict.fromkeys(CUTS),
                          'hit': False, 'hit_seconds': CAP, 'seconds': time.perf_counter()-start,
                          'snapshots': dict.fromkeys(CUTS), 'trace': [], 'routes': {}}
            end_ticks = base.monitor.ticks()
            result['cpu_busy'] = 1 - (end_ticks[0]-start_ticks[0])/max(1, end_ticks[1]-start_ticks[1])
            row['records'][arm] = result
            try:
                check_pause()
            except InterruptedError as exc:
                row['reason'] = str(exc)
                break
            if result['cpu_busy'] > plan['cpu_limit']:
                row['reason'] = 'system_cpu'
                break
            if acceptance_pause:
                row['reason'] = 'acceptance_pause'
                break
            save_block(path, row)
        if row['reason'] == 'incomplete':
            row['reason'] = None
        save_block(path, row)
        if row['reason'] is None:
            break
        if row['reason'] != 'system_cpu':
            raise InterruptedError(row['reason'])
        print(f'{stem}: CPU retry {attempt+1}', flush=True)
        time.sleep(2)
    else:
        raise RuntimeError(f'No valid pair for {stem}')
    validated_pair(row, order)
    save_block(final, row)
    return row


def extract(record, ref):
    trace = record['trace']
    first = next((item for item in trace
                  if item['seconds'] <= CAP and item['objective'] <= ref['target']), None)
    assert record['hit'] == (first is not None)
    assert record['hit_seconds'] == (first['seconds'] if first else CAP)
    assert record['failure'] == (record['snapshots']['2s'] is None)
    for label, cutoff in CUTS.items():
        valid = [r for r in trace if r['seconds'] <= cutoff]
        snapshot = record['snapshots'][label]
        assert snapshot == (valid[-1] if valid else None)
        assert record['gap'][label] == (runner.gap(snapshot['objective'], ref['baseline']) if snapshot else None)
    return {
        'Q': record['gap']['2s'], 'T': record['hit_seconds'], 'F': record['gap']['5.09s'],
        'H': int(record['hit']), 'gap_3.5s': record['gap']['3.5s'],
        'hit_iteration': first['iteration'] if first else None,
        'iterations_at_2s': (record['snapshots']['2s'] or {}).get('iteration', 0),
        'iterations_at_5.09s': (record['snapshots']['5.09s'] or {}).get('iteration', 0),
        'cpu_busy': record['cpu_busy'], 'failure': record['failure'],
    }


def folders(path):
    for name in ('attempts', 'raw', 'references'):
        (path / name).mkdir(parents=True, exist_ok=True)


def acceptance(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    verified = folder / 'verified.json'
    if verified.exists():
        assert read(verified)['protocol_sha256'] == sha(PLAN)
        return
    folders(folder)
    case = plan['smoke']
    first, second = case['blocks'][:2]
    saved = measure(folder, case, first, archive, models, solve, aco, plan)
    path_complete = folder / 'raw' / f'{case["id"]}_{first["seed"]}.json'
    marker = folder / 'test_pause.json'
    if not marker.exists():
        try:
            measure(folder, case, second, archive, models, solve, aco, plan, acceptance_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'completed_sha256': sha(path_complete)})
            raise
        raise AssertionError('Expected controlled interruption after one timed arm')
    recovered = measure(folder, case, second, archive, models, solve, aco, plan)
    assert sha(path_complete) == read(marker)['completed_sha256']
    partials = [read(path)['row'] for path in (folder / 'attempts').glob('*.json')
                if read(path)['row']['reason'] == 'acceptance_pause']
    assert partials and len(partials[-1]['records']) == 1
    assert recovered['attempt'] > partials[-1]['attempt'] and recovered['order'] == partials[-1]['order']
    points = archive[case['id']]
    score = models[base.REFERENCE]
    for arm in ARMS:
        prior = base.trajectory(points, first['seed'], score, (arm,), 0, 1, aco, plan, fixed=3)
        rec = saved['records'][arm]
        extract(rec, saved['reference'])
        run = rec['trace'][:3]
        assert [r['objective'] for r in run] == [r['objective'] for r in prior['trace']]
        assert all(rec['routes'][a['route_key']] == prior['routes'][b['route_key']]
                   for a, b in zip(run, prior['trace']))
    impossible = {**saved['reference'], 'target': 0}
    miss = runner.timed(points, first['seed'], score, aco, 'B', impossible, plan)
    extract({**miss, 'cpu_busy': 0}, impossible)
    assert miss['hit_seconds'] == CAP and not miss['hit']
    write(verified, {'protocol_sha256': sha(PLAN), 'completed_sha256': sha(path_complete),
                     'B_and_A_routes_match': True, 'miss_penalty_seconds': CAP,
                     'retained_attempt_order': recovered['order'], 'replacement_attempt': recovered['attempt']})


def summarize(blocks, plan):
    assert len(blocks) == TOTAL and len({(r['identity']['map'], r['identity']['seed']) for r in blocks}) == TOTAL
    table = []
    for block in blocks:
        ident = {k: block['identity'][k] for k in ('map', 'seed', 'distribution')}
        for arm, row in block['records'].items():
            table.append({**ident, 'arm': arm, 'first_arm': block['order'][0],
                          **extract(row, block['reference'])})
    assert len(table) == 384
    lookups = {(r['map'], r['seed'], r['arm']): r for r in table}
    cases = plan['cases']
    draws = base.bootstrap(cases, plan)
    overall, vectors = {}, {}
    for arm in ARMS:
        records = [r for r in table if r['arm'] == arm]
        overall[arm] = {'hits': sum(r['H'] for r in records), 'failures': sum(r['failure'] for r in records)}
        vectors[arm] = {}
        for key in ('T', 'Q', 'F', 'H'):
            values = np.array([[lookups[c['id'], b['seed'], arm][key] for b in c['blocks']]
                               for c in cases], dtype=float).mean(axis=1)
            vectors[arm][key] = values
            overall[arm][key] = float(values.mean()) if np.isfinite(values).all() else None
    comparisons, gates = {}, {}
    thresholds, tail = plan['thresholds'], plan['tail']
    for key, metric in [('R', 'T'), ('Q', 'Q'), ('F', 'F'), ('H', 'H')]:
        a, b = (vectors[arm][metric] for arm in ARMS)
        result = runner.stats(b, draws, a, tail) if key == 'R' else runner.stats(b-a, draws, tail=tail)
        comparisons[key] = result
        if result is None:
            gates[key] = 'missing'
            continue
        limit = thresholds[key]
        if key == 'R':
            point, bound = result['estimate'] <= limit, result['adjusted_upper'] < 1
        elif key == 'H':
            point, bound = result['estimate'] >= limit, result['adjusted_lower'] >= limit
        else:
            point, bound = result['estimate'] <= limit, result['adjusted_upper'] <= limit
        gates[key] = 'pass' if point and bound else ('point_missed' if not point else 'uncertain')
    failures = sum(g['failures'] for g in overall.values())
    speed_direction = comparisons['R']['adjusted_upper'] < 1
    protection_pass = all(gates[m] == 'pass' for m in ('Q', 'F', 'H')) and failures == 0
    speed_pass = gates['R'] == 'pass' and protection_pass

    ctime = vectors['B']['T'] - vectors['A']['T']
    by_dist = {}
    for dist in [*base.DIST, 'overall']:
        keep = np.array([dist == 'overall' or c['dist'] == dist for c in cases])
        counts = ctime[keep]
        by_dist[dist] = {
            'time_ratio': float(vectors['B']['T'][keep].mean()/vectors['A']['T'][keep].mean()),
            'A_hit_rate': float(vectors['A']['H'][keep].mean()),
            'B_hit_rate': float(vectors['B']['H'][keep].mean()),
            'B_faster_maps': int(sum(counts < 0)), 'A_faster_maps': int(sum(counts > 0)),
            'tied_maps': int(sum(counts == 0)),
        }
    paired_hits = Counter()
    matched = []
    for block in blocks:
        case, seed = (block['identity'][k] for k in ('map', 'seed'))
        a, b = (lookups[case, seed, arm] for arm in ARMS)
        label = ('both' if a['H'] and b['H'] else 'A_only' if a['H'] else
                 'B_only' if b['H'] else 'neither')
        paired_hits[label] += 1
        if label == 'both':
            matched.append([a['hit_iteration'], b['hit_iteration']])
    hit_table = [{'outcome': key, 'pairs': paired_hits[key]} for key in ('both', 'A_only', 'B_only', 'neither')]
    attempted = [read(path)['row'] for path in (OUT / 'attempts').glob('*.json')]
    invalid = Counter(row['reason'] for row in attempted if row['reason'])
    high = max(row['cpu_busy'] for row in table)
    assert high <= plan['cpu_limit']
    result = {'api_calls': 0, 'maps': len(cases), 'blocks': len(blocks), 'measurements': len(table),
              'overall': overall, 'comparisons': comparisons, 'gates': gates,
              'speed_direction_confirmed': speed_direction, 'protective_limits_pass': protection_pass,
              'speed_pass': speed_pass, 'by_distribution': by_dist,
              'paired_hits': dict((r['outcome'], r['pairs']) for r in hit_table),
              'both_hit_mean_iterations': np.mean(matched, axis=0).tolist() if matched else None,
              'maximum_valid_cpu_busy': high, 'invalid_attempts': dict(invalid)}
    runner.csv_atomic(OUT / 'timing_per_seed.csv', table)
    runner.csv_atomic(OUT / 'paired_hits.csv', hit_table)
    return result


def report(summary):
    a, b = [summary['overall'][arm] for arm in ARMS]
    ratio = summary['comparisons']['R']
    low, high = ratio['ci95']
    protection = summary['protective_limits_pass']
    if summary['speed_pass']:
        decision = 'B 通过相对 A 的速度档判定。下一阶段可与其余冻结强参照同题比较。'
    elif summary['speed_direction_confirmed'] and protection:
        decision = '速度改善复现，幅度未达到速度档。本轮结束对同一 B 的连续追验。'
    elif ratio['adjusted_lower'] > 1:
        decision = '本轮结果支持 B 平均达标更慢。速度档未通过。'
    else:
        decision = '本轮未达到速度档标准。判定表列出了证据不足或点估计未达到的项目。'
    lines = ['# 全程近邻规则 B 达标速度独立复验', '',
             '48 张新 TSP400 地图，每图四个种子，共 192 个配对块和 384 次正式计时。API 调用 0 次。', '',
             f'A（TUNE_4_10）平均达标 {a["T"]:.4f} 秒，B 为 {b["T"]:.4f} 秒。'
             f'B/A 的时间比为 {ratio["estimate"]:.4f}，双侧 95% 区间 [{low:.4f}, {high:.4f}]，'
             f'调整后上界 {ratio["adjusted_upper"]:.4f}。'
             f'按预定判定，速度改善方向{"得到支持" if summary["speed_direction_confirmed"] else "证据不足"}。',
             '', '| 指标 | B 相对 A | 双侧 95% 区间 | 单侧判定界限 | 判定 |',
             '|---|---:|---:|---:|---|']
    names = {'pass': '通过', 'point_missed': '点估计未达门槛', 'uncertain': '区间跨界', 'missing': '缺失'}
    for metric, r in summary['comparisons'].items():
        gate = names[summary['gates'][metric]]
        if r is None:
            lines.append(f'| {metric} | 缺失 | 缺失 | 缺失 | {gate} |')
            continue
        scale = 100 if metric == 'H' else 1
        adj = r['adjusted_lower'] if metric == 'H' else r['adjusted_upper']
        low, high = (x*scale for x in r['ci95'])
        lines.append(f'| {metric} | {r["estimate"]*scale:.4f} | [{low:.4f}, {high:.4f}] | {adj*scale:.4f} | {gate} |')
    h = summary['paired_hits']
    lines.extend(['', 'Q 和 F 分别为 2 秒和 5.09 秒的 gap 差，H 为命中率差，单位均为百分点。',
                  f'A 命中 {a["hits"]}/192 次，B 命中 {b["hits"]}/192 次。'
                  f'双方命中 {h["both"]} 次，仅 A 命中 {h["A_only"]} 次，仅 B 命中 {h["B_only"]} 次，'
                  f'双方未命中 {h["neither"]} 次。', '', decision])
    if summary['speed_pass'] and ratio['adjusted_upper'] > .90:
        lines.append('点估计达到 10% 的项目幅度线。统计区间支持加速方向，实际改善仍可能低于 10%。')
    iterations = summary['both_hit_mean_iterations']
    if iterations is not None:
        lines += ['', f'在双方均达标的配对中，A 和 B 平均分别用 {iterations[0]:.2f} 和 {iterations[1]:.2f} 次迭代达标。'
                  '这项辅助分析只描述双方均命中的记录，主要计时使用完整配对。']
    lines += ['', f'正式算法失败 {a["failures"] + b["failures"]} 条。作废尝试 {sum(summary["invalid_attempts"].values())} 次。'
              f'累计运行会话约 {summary["session_seconds"]/60:.1f} 分钟。']
    temp = OUT / '结论.tmp'
    temp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temp.replace(OUT / '结论.md')


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    state_path = OUT / 'state.json'
    if state_path.exists() and read(state_path)['status'] == 'completed':
        print('Completed previously. Existing results retained.', flush=True)
        return
    start = time.perf_counter()
    already_elapsed = sum(read(path)['seconds'] for path in OUT.glob('session_*.json'))
    previous = base.previous
    previous.engine.source = previous.source
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in plan['references']}
    folders(OUT)
    blocks = []
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            acceptance(archive, models, solve, aco, plan)
            for case in plan['cases']:
                for block in case['blocks']:
                    blocks.append(measure(OUT, case, block, archive, models, solve, aco, plan))
                    n = len(blocks)
                    write(state_path, {'status': 'running', 'blocks': n, 'total': TOTAL, 'api_calls': 0})
                    if n == 1 or n % 8 == 0:
                        print(f'{n}/{TOTAL} paired blocks: {case["id"]}', flush=True)
        summary = summarize(blocks, plan)
        summary['session_seconds'] = already_elapsed + time.perf_counter()-start
        write(OUT / 'summary.json', summary)
        report(summary)
        write(state_path, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'api_calls': 0})
    except InterruptedError as exc:
        write(state_path, {'status': 'paused', 'reason': str(exc), 'blocks': len(blocks),
                           'total': TOTAL, 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-start})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Resume the frozen experiment')
    arguments = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run(arguments.resume)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
