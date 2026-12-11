"""Independent, paired confirmation of the frozen directed 2-opt rule."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import directed_two_opt_timing as frozen
import numpy as np
import torch

base, runner, prior = frozen.base, frozen.runner, frozen.prior
read, write, sha = frozen.read, frozen.write, frozen.sha
save_block, load_block = frozen.save_block, frozen.load_block
OUT = frozen.OUT.parent / '20261203_定向换边达标速度与质量独立复验'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_定向换边达标速度与质量独立复验_20261203.txt')
ARMS = ('B', frozen.C)
TOTAL = 192


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(frozen.PLAN)
    base.timing.verify(old)
    assert read(frozen.OUT / 'state.json')['confirmation_blocks'] == 0
    parts = base.timing.datasets(DATA, {'directed_smoke': 1, 'directed_confirmation': 12}, 7726120300)
    cases = parts['directed_confirmation']
    smoke = parts['directed_smoke']
    assert Counter(case['dist'] for case in cases) == dict.fromkeys(base.DIST, 12)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {name: base.fingerprint(archive[name]) for name in archive.files}
    hashes = set(fingerprints.values())
    assert len(hashes) == len(cases)+len(smoke) == 52
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    array = archive[name]
                except ValueError:  # Object arrays are not coordinate inputs.
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in hashes for p in array.reshape(-1, 400, 2)), path
    older_seeds = {block['seed'] for group in old['maps'].values()
                   for case in group for block in case['blocks']}
    random_seed = 1866120301
    rng = random.Random(random_seed)
    for i, case in enumerate([*cases, *smoke]):
        case['coordinate_seed'] = case.pop('seed') + 3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
        seeds = [1866120400 + 17*i + offset for offset in range(4)]
        assert older_seeds.isdisjoint(seeds)
        b_first = set(rng.sample(seeds, 2))
        case['blocks'] = [{'seed': seed, 'order': list(ARMS if seed in b_first else ARMS[::-1])}
                          for seed in seeds]
    batches = [[] for _ in range(4)]
    for dist in base.DIST:
        group = [case for case in cases if case['dist'] == dist]
        rng.shuffle(group)
        for i, batch in enumerate(batches):
            batch.extend(group[3*i:3*(i+1)])
    for batch in batches:
        rng.shuffle(batch)
    locked = [Path(__file__), DESIGN, frozen.PLAN, DATA]
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'source_protocol_sha256': sha(frozen.PLAN),
            'maps': {'confirmation': [case for batch in batches for case in batch], 'repair_smoke': smoke},
            'batches': [[case['id'] for case in batch] for batch in batches],
            'deduplicated_against': [str(path) for path in sorted(history)],
            'arms': {arm: old['arms'][arm] for arm in ARMS}, 'map_order_seed': random_seed,
            'bootstrap_seed': 1866120333, 'bootstrap_draws': 20000, 'tail': .0125,
            'thresholds': {'R': .9, 'G2_protect': -.25, 'G2_quality': .25, 'G_final': -.25, 'H': -.05},
            'metrics': 'C/B ratio of mean target times; quality gains are B minus C; hits are C minus B',
            'api_calls': 0, 'python': sys.version, 'python_executable': sys.executable,
            'numpy': np.__version__, 'torch': str(torch.__version__)}
    write(PLAN, plan)
    return plan


def pause_reason():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def check_pause():
    if reason := pause_reason():
        raise InterruptedError(reason)


def measure(folder, case, block, archive, models, solve, aco, plan, test_pause=False):
    points = archive[case['id']]
    assert base.fingerprint(points) == case['coordinate_sha256']
    seed, order = block['seed'], block['order']
    tag = frozen.identity(case, seed, sha(PLAN))
    name = frozen.block_path(case, seed)
    ref_path = folder / 'references' / name
    if ref_path.exists():
        ref = load_block(ref_path, tag)
    else:
        check_pause()
        b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        target = solve(points, seed+plan['target_seed_offset'], models['SO_05'], aco,
                       max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'],
               'target': target['trace'][-1]['objective']}
        assert all(math.isfinite(ref[k]) and ref[k] > 0 for k in ('baseline', 'target'))
        save_block(ref_path, ref)
    tag = {**tag, 'reference_sha256': sha(ref_path)}
    final = folder / 'raw' / name
    if final.exists():
        row = load_block(final, tag)
        assert row['reason'] is None and row['order'] == order and set(row['records']) == set(ARMS)
        return row
    for attempt in range(plan['attempt_limit']):
        check_pause()
        path = folder / 'attempts' / f'{Path(name).stem}_{attempt:02}.json'
        if path.exists():
            row = load_block(path, tag)
            if row['reason'] is None:
                break
            continue
        row = {'identity': tag, 'order': order, 'reference': ref, 'records': {},
               'reason': 'incomplete', 'attempt': attempt}
        save_block(path, row)
        for arm in order:
            if reason := pause_reason():
                row['reason'] = reason
                break
            start_ticks = base.monitor.ticks()
            result = frozen.trajectory(points, seed, models[base.REFERENCE], aco, arm, ref, plan)
            end_ticks = base.monitor.ticks()
            busy = 1-(end_ticks[0]-start_ticks[0])/max(1, end_ticks[1]-start_ticks[1])
            row['records'][arm] = {**result, 'cpu_busy': busy}
            reason = pause_reason()
            if reason or busy > plan['cpu_limit'] or test_pause:
                row['reason'] = reason or ('system_cpu' if busy > plan['cpu_limit'] else 'acceptance_pause')
                break
            save_block(path, row)
        if row['reason'] == 'incomplete':
            row['reason'] = None
        save_block(path, row)
        if row['reason'] is None:
            break
        if row['reason'] != 'system_cpu':
            raise InterruptedError(row['reason'])
        print(f'{folder.name} {Path(name).stem}: CPU retry {attempt+1}', flush=True)
        time.sleep(2)
    else:
        raise RuntimeError(f'Attempt budget exhausted for {name}')
    assert row['order'] == order and set(row['records']) == set(ARMS)
    save_block(final, row)
    return row


def validate(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    prior.prior.folders(folder)
    path = folder / 'verified.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    case = plan['maps']['repair_smoke'][0]
    first, second = case['blocks'][:2]
    checks = folder / 'rule_checks.json'
    if not checks.exists():
        points = archive[case['id']]
        seed, score = first['seed'], models[base.REFERENCE]
        ref = {'target': 0, 'baseline': 1}
        result = {arm: frozen.trajectory(points, seed, score, aco, arm, ref, plan, fixed=48) for arm in ARMS}
        old_b = prior.trajectory(points, seed, score, aco, 'B', ref, plan, fixed=48)
        assert all(not r['algorithm_error'] for r in result.values())
        def trace(r):
            return [(s['objective'], r['routes'][s['route_key']], s['pheromone_sha256'])
                    for s in r['trace']]
        assert trace(result['B']) == trace(result[frozen.C]) == trace(old_b)
        assert len(old_b['trace']) == 48 and all(a['evaluated'] == 256 for a in result[frozen.C]['repairs'])
        events = [{'seconds': 1.99, 'objective': 12, 'source': 'raw'},
                  {'seconds': 2.01, 'objective': 9, 'source': 'repair'},
                  {'seconds': frozen.CAP+.01, 'objective': 7, 'source': 'repair'}]
        for target, hit, sec in ((13, True, 1.99), (10, True, 2.01), (8, False, frozen.CAP)):
            scored = prior.score_events(events, [], {'target': target, 'baseline': 20})
            assert (scored['hit'], scored['hit_seconds']) == (hit, sec)
            assert scored['snapshots']['2s'] == events[0] and scored['snapshots']['5.09s'] == events[1]
        write(checks, {'iterations': 48, 'old_B_and_new_B_C_raw_trace_match': True,
                       'deadline_and_miss_cases': 3})
    measure(folder, case, first, archive, models, solve, aco, plan)
    first_file = folder / 'raw' / frozen.block_path(case, first['seed'])
    marker = folder / 'paused.json'
    if not marker.exists():
        try:
            measure(folder, case, second, archive, models, solve, aco, plan, test_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(first_file)})
            raise
        raise AssertionError('Expected an interrupted smoke block')
    resumed = measure(folder, case, second, archive, models, solve, aco, plan)
    partials = [row for p in (folder / 'attempts').glob('*.json')
                if (row := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(partials) == len(partials[0]['records']) == 1
    assert resumed['attempt'] > partials[0]['attempt'] and resumed['order'] == partials[0]['order']
    assert read(marker)['first_sha256'] == sha(first_file)
    write(path, {'protocol_sha256': sha(PLAN), 'rule_checks_sha256': sha(checks),
                 'completed_smoke_block_sha256': sha(first_file), 'replacement_attempt': resumed['attempt']})
    print('Acceptance complete: fixed-iteration trajectories, cutoff, miss penalty, and resume verified.', flush=True)


def collect(archive, models, solve, aco, plan):
    folder = OUT / 'confirmation'
    prior.prior.folders(folder)
    blocks = []
    for index, case in enumerate(plan['maps']['confirmation']):
        for block in case['blocks']:
            blocks.append(measure(folder, case, block, archive, models, solve, aco, plan))
            count = len(blocks)
            write(OUT / 'state.json', {'status': 'running', 'blocks': count, 'total': TOTAL,
                                       'batch': index//12+1, 'api_calls': 0})
            if count == 1 or count % 16 == 0:
                print(f'Independent confirmation: {count}/{TOTAL} paired blocks', flush=True)
    assert len(blocks) == len(list((folder / 'raw').glob('*.json'))) == TOTAL
    return blocks


def summarize(blocks, plan):
    folder = OUT / 'confirmation'
    cases = plan['maps']['confirmation']
    rows = [frozen.row_metrics(block, arm) for block in blocks for arm in ARMS]
    assert all(row['cpu_busy'] <= plan['cpu_limit'] for row in rows)
    keyed = {(r['map'], r['seed'], r['arm']): r for r in rows}
    assert len(keyed) == len(rows) == 384
    columns = (*frozen.CORE, *frozen.COSTS)
    maps = []
    for case in cases:
        for arm in ARMS:
            group = [keyed[(case['id'], block['seed'], arm)] for block in case['blocks']]
            maps.append({'map': case['id'], 'dist': case['dist'], 'arm': arm,
                         **{k: float(np.mean([r[k] for r in group])) if all(r[k] is not None for r in group) else None
                            for k in columns}, 'failures': sum(r['failure'] for r in group)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', maps)
    vectors = {arm: {k: np.array([row[k] for row in maps if row['arm'] == arm], dtype=float)
                     for k in columns} for arm in ARMS}
    def mean(v):
        return float(v.mean()) if np.isfinite(v).all() else None
    overall = {arm: {**{k: mean(v) for k, v in vectors[arm].items()},
                     'hits': sum(r['H'] for r in rows if r['arm'] == arm),
                     'failures': sum(r['failure'] for r in rows if r['arm'] == arm)}
               for arm in ARMS}
    b, c = vectors['B'], vectors[frozen.C]
    draws = base.bootstrap(cases, plan)
    delta = {'G2': b['Q']-c['Q'], 'G_final': b['F']-c['F'], 'H': c['H']-b['H']}
    metrics = {k: runner.stats(v, draws, tail=plan['tail']) for k, v in delta.items()}
    metrics['R'] = runner.stats(c['T'], draws, b['T'], tail=plan['tail'])
    limits = plan['thresholds']
    usable = not any(r['failures'] for r in overall.values()) and all(m is not None for m in metrics.values())
    r, q = metrics['R'], metrics['G2']
    checks = {'score_complete': usable,
              'speed_direction': bool(r and r['adjusted_upper'] < 1),
              'speed_point_meets_10pct': bool(r and r['estimate'] <= limits['R']),
              'speed_bound_meets_10pct': bool(r and r['adjusted_upper'] <= limits['R']),
              'quality_direction': bool(q and q['adjusted_lower'] > 0),
              'quality_point_meets_0_25pp': bool(q and q['estimate'] >= limits['G2_quality']),
              'quality_bound_meets_0_25pp': bool(q and q['adjusted_lower'] >= limits['G2_quality'])}
    for name, limit in (('G2', 'G2_protect'), ('G_final', 'G_final'), ('H', 'H')):
        m = metrics[name]
        checks[f'protect_{name}'] = bool(m and min(m['estimate'], m['adjusted_lower']) >= limits[limit])
    checks['confirmed_speed_reference'] = all(checks[k] for k in
        ('score_complete', 'speed_direction', 'speed_point_meets_10pct', 'protect_G2', 'protect_G_final', 'protect_H'))
    checks['confirmed_joint_gain'] = checks['confirmed_speed_reference'] and checks['quality_direction']
    checks['confirmed_quality_direction'] = usable and checks['quality_direction']
    construction, repair = b['Q']-c['raw_Q'], c['raw_Q']-c['Q']
    assert np.allclose(delta['G2'], construction+repair, equal_nan=True, atol=1e-10)
    dist = {}
    for name in base.DIST:
        keep = [case['dist'] == name for case in cases]
        dist[name] = {'G2_pp': mean(delta['G2'][keep]), 'R': mean(c['T'][keep])/mean(b['T'][keep]),
                      'H_delta': mean(delta['H'][keep]), 'repair_gain_pp': mean(repair[keep]),
                      'construction_difference_pp': mean(construction[keep])}
    hits = Counter((block['records']['B']['hit'], block['records'][frozen.C]['hit']) for block in blocks)
    invalid = Counter(reason for path in (folder / 'attempts').glob('*.json')
                      if (reason := read(path)['row']['reason']) is not None)
    decision = '改进版 C 的达标速度与 2 秒质量收益在独立地图上复现。' if checks['confirmed_joint_gain'] else (
        '改进版 C 通过速度参照条件。' if checks['confirmed_speed_reference'] else '改进版 C 未通过完整速度参照条件。')
    return {'decision': decision, 'maps': len(cases), 'blocks': len(blocks), 'measurements': len(rows),
            'api_calls': 0, 'overall': overall, 'metrics': metrics, 'checks': checks,
            'decomposition': {'construction_difference_pp': runner.stats(construction, draws),
                              'direct_repair_gain_pp': runner.stats(repair, draws)},
            'by_distribution': dist,
            'paired_hits': {label: hits[tup] for label, tup in
                            zip(('both', 'B_only', 'C_only', 'neither'), ((1, 1), (1, 0), (0, 1), (0, 0)))},
            'first_hit_from_repair': sum(r['arm'] == frozen.C and r['hit_source'] == 'repair' for r in rows),
            'invalid_attempts': dict(invalid)}


def report(summary):
    lines = ['# TSP400 定向换边的达标速度与质量独立复验', '', summary['decision'], '',
             f'48 张新地图，192 个配对块，384 次计时。全程零 API，累计 {summary["session_seconds"]/60:.1f} 分钟。', '',
             '| 组 | 2 秒 gap | 最终 gap | 平均达标时间（秒） | 命中 |',
             '|---|---:|---:|---:|---:|']
    def fmt(value):
        return f'{value:.4f}' if value is not None else '缺失'
    for arm, row in summary['overall'].items():
        lines.append(f'| {arm} | {fmt(row["Q"])} | {fmt(row["F"])} | {fmt(row["T"])} | {row["hits"]}/192 |')
    lines += ['', '| 指标 | 点估计 | 95% 区间 | 判定使用的单侧 98.75% 界限 |',
              '|---|---:|---:|---:|']
    labels = {'R': '达标时间比 C/B', 'G2': '2 秒质量改善，百分点',
              'G_final': '最终质量改善，百分点', 'H': '命中率增量，百分点'}
    for k in ('R', 'G2', 'G_final', 'H'):
        m = summary['metrics'][k]
        if m is None:
            lines.append(f'| {labels[k]} | 缺失 | 缺失 | 缺失 |')
            continue
        factor = 100 if k == 'H' else 1
        lo, hi = (value*factor for value in m['ci95'])
        bound = m['adjusted_upper' if k == 'R' else 'adjusted_lower']*factor
        lines.append(f'| {labels[k]} | {m["estimate"]*factor:.4f} | [{lo:.4f}, {hi:.4f}] | {bound:.4f} |')
    checks = summary['checks']
    lines += ['', '时间比越低越好，质量改善与命中率增量越高越好。区间按四类地图分层重抽样。',
              f'节省 10% 时间的点估计条件通过情况为 {"通过" if checks["speed_point_meets_10pct"] else "未通过"}。',
              f'0.25 个百分点的质量幅度条件通过情况为 {"通过" if checks["quality_point_meets_0_25pp"] else "未通过"}。',
              '', '| 地图分布 | 2 秒改善，百分点 | 时间比 C/B |', '|---|---:|---:|']
    for name, values in summary['by_distribution'].items():
        lines.append(f'| {name} | {fmt(values["G2_pp"])} | {fmt(values["R"])} |')
    lines += ['', f'C 首次通过修后路线达标 {summary["first_hit_from_repair"]} 次。',
              '逐项判定、修路收益、构造进度差、配对命中与计时重试详见 summary.json。',
              '本轮证据来自 B 与 C 的固定规则配对比较。']
    temp = OUT / '结论.tmp'
    temp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    temp.replace(OUT / '结论.md')


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Independent confirmation already completed.', flush=True)
        return 0
    started = time.perf_counter()
    earlier = sum(read(path)['seconds'] for path in OUT.glob('session_*.json'))
    previous = base.previous
    previous.engine.source = previous.source
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            validate(archive, models, solve, aco, plan)
            blocks = collect(archive, models, solve, aco, plan)
        result = summarize(blocks, plan)
        result['protocol_sha256'] = sha(PLAN)
        result['session_seconds'] = earlier+time.perf_counter()-started
        write(OUT / 'summary.json', result)
        report(result)
        write(status, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'batch': 4, 'api_calls': 0})
        print('Independent confirmation complete.', flush=True)
        return 0
    except InterruptedError as exc:
        progress = read(status) if status.exists() else {'blocks': 0, 'total': TOTAL}
        write(status, {**progress, 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
        return 75 if str(exc) == 'acceptance_pause' else 0
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            sys.exit(run(args.resume))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
