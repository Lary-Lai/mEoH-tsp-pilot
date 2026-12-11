"""Paired zero-API TSP400 experiment for the B-to-A heuristic switch."""

import argparse
import copy
import csv
import hashlib
import json
import math
import msvcrt
from pathlib import Path
import pickle
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import structure_complementarity as base
import torch

OUT = base.OUT.parent / '20261202_B前期近邻与第24次切换验证'
DESIGN = HERE / '实验流程设计_B前期近邻规则与第24次迭代切换_20261202.txt'
DATA = OUT / 'cases.npz'
PLAN = OUT / 'protocol.json'
PRIMARY = 'B24_to_A'
PREVIOUS = 'B1s_to_A'
GROUPS = ('A', 'B', PRIMARY, PREVIOUS)
read, write, sha = base.read, base.write, base.sha
CAP, CUTS = base.CAP, base.CUTS


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    earlier = read(base.OUT / 'protocol.json')
    base.timing.verify(earlier)
    assert earlier['deadlines'] == CUTS
    manifests = base.timing.datasets(DATA, {'switch_smoke': 1, 'switch_test': 8}, 7426120200)
    cases = [case for split in manifests.values() for case in split]
    with np.load(DATA, allow_pickle=False) as points:
        for i, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = base.fingerprint(points[case['id']])
            case['solver_seeds'] = [1826120200 + 17*i + j for j in range(4)]
    fingerprints = {c['coordinate_sha256'] for c in cases}
    assert len(fingerprints) == len(cases) == 36
    old_archives = [base.DATA, *sorted((HERE / 'runs').rglob('*.npz'))]
    for old_path in old_archives:
        with np.load(old_path, allow_pickle=False) as old:
            for key in old.files:
                try:
                    dataset = old[key]
                except ValueError:
                    continue
                if dataset.shape[-2:] == (400, 2) and dataset.dtype.kind in 'fiu':
                    for points in dataset.reshape(-1, 400, 2):
                        assert base.fingerprint(points) not in fingerprints, old_path
    references = {name: earlier['reference_sources'][name] for name in (base.REFERENCE, 'B0', 'SO_05')}
    files = [*map(Path, earlier['files']), Path(__file__), DESIGN, DATA,
             base.OUT / 'protocol.json', *map(Path, references.values())]
    plan = {
        'files': {str(p): sha(p) for p in files}, 'references': references,
        'checked_historical_archives': list(map(str, old_archives)),
        'cases': manifests['switch_test'], 'smoke': manifests['switch_smoke'][0],
        'map_order_seed': 1826120348, 'bootstrap_seed': 1826120412,
        'bootstrap_draws': 20000, 'seeds_per_map': 4, 'cpu_limit': .25,
        'attempt_limit': 20, 'ants': 12, 'distance_distributions': list(base.DIST),
        'order': 'Random(seed + 17 * attempt).shuffle(GROUPS); randomized map order once with map_order_seed',
        'groups': {'A': 'full A', 'B': 'full B', PRIMARY: 'B through iteration 24, then A',
                   PREVIOUS: 'B until first completed iteration at or after 1 s, then A'},
        'neighbors': earlier['neighbors'], 'far_multiplier': earlier['far_multiplier'],
        'switch_seconds': 1.0, 'switch_iterations': 24, 'mechanism_endpoint': 48,
        'baseline_iterations': 40, 'target_iterations': 60, 'target_seed_offset': 91373,
        'deadlines': CUTS, 'thresholds': {'Q': -.25, 'T': 1.10, 'F': .25, 'H': -.05},
        'mechanism_tail': .025, 'timing_tail': .0125, 'api_calls': 0,
        'metrics': {'Q': '2s normalized gap difference', 'F': '5.09s normalized gap difference',
                    'T': 'ratio of mean time to target, misses capped', 'H': 'paired hit rate difference'},
        'missing': 'Record missing routes and failed groups. A comparison uses all paired maps or is marked unavailable for the missing metric. No successful-only selection.',
        'versions': {'python': sys.version, 'numpy': np.__version__, 'torch': str(torch.__version__)},
    }
    write(PLAN, plan)
    return plan


def digest_object(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def distances(points):
    result = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(result, 1.)
    return result


def gap(cost, denominator):
    return 100 * (cost/denominator - 1)


def fixed_steps(solver, start, end):
    trace, routes = [], {}
    previous = None
    for index in range(start, end + 1):
        cost = float(solver.run(1))
        assert math.isfinite(cost) and cost > 0
        if cost != previous:
            route = solver.shortest_path.tolist()
            base.audit_route(route, cost, solver.distances.numpy())
            routes[str(index)] = route
        previous = cost
        trace.append({'iteration': index, 'objective': cost, 'route_key': next(reversed(routes))})
    return {'trace': trace, 'routes': routes}


def rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def rng_restore(states):
    py, numpy, cpu = states
    random.setstate(py)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)


def mechanism(points, seed, score, aco, ref, plan, audit=False):
    started = time.perf_counter()
    ds = distances(points)
    ds32 = ds.astype(np.float32)
    a = base.build_heuristic(ds, score, 'A', plan)
    b = base.build_heuristic(ds, score, 'B', plan)
    split, end = plan['switch_iterations'], plan['mechanism_endpoint']
    seed_all(seed)
    prefix_a = fixed_steps(aco(ds32, a, n_ants=plan['ants']), 1, split)
    seed_all(seed)
    solver_b = aco(ds32, b, n_ants=plan['ants'])
    prefix_b = fixed_steps(solver_b, 1, split)
    # The frozen ACO keeps all mutable solver state on the instance.
    checkpoint, states = copy.deepcopy(solver_b), rng_snapshot()
    checkpoint_tensors = ('distances', 'heuristic', 'pheromone', 'shortest_path', 'lowest_cost')
    hashes = {name: hashlib.sha256(getattr(checkpoint, name).numpy().tobytes()).hexdigest()
              for name in checkpoint_tensors}
    hashes.update({'iteration': split,
                   'python_rng': hashlib.sha256(pickle.dumps(states[0])).hexdigest(),
                   'numpy_rng': hashlib.sha256(pickle.dumps(states[1])).hexdigest(),
                   'torch_rng': hashlib.sha256(states[2].numpy().tobytes()).hexdigest()})
    branches = {}
    for name, matrix in [('continue_B', b), ('switch_to_A', a)]:
        child = copy.deepcopy(checkpoint)
        if name == 'switch_to_A':
            child.heuristic = matrix.clone()
        if audit:
            assert torch.equal(child.heuristic, matrix)
        rng_restore(states)
        branches[name] = fixed_steps(child, split + 1, end)
    if audit:
        seed_all(seed)
        uninterrupted = fixed_steps(aco(ds32, b, n_ants=plan['ants']), 1, end)
        resumed_rows = prefix_b['trace'] + branches['continue_B']['trace']
        resumed_routes = {**prefix_b['routes'], **branches['continue_B']['routes']}
        assert [(r['objective'], resumed_routes[r['route_key']]) for r in resumed_rows] == [
            (r['objective'], uninterrupted['routes'][r['route_key']]) for r in uninterrupted['trace']]
    trajectories = {'A24': prefix_a, 'B24': prefix_b, **branches}
    gaps = {name: gap(row['trace'][-1]['objective'], ref['baseline']) for name, row in trajectories.items()}
    return {'checkpoint': hashes, 'gaps': gaps, 'trajectories': trajectories,
            'M1': gaps['B24'] - gaps['A24'], 'M2': gaps['switch_to_A'] - gaps['continue_B'],
            'seconds': time.perf_counter()-started}


def timed(points, seed, score, aco, group, ref, plan):
    seed_all(seed)
    start = time.perf_counter()
    ds = distances(points)
    ds32 = ds.astype(np.float32)
    heuristic = base.build_heuristic(ds, score, 'A' if group == 'A' else 'B', plan)
    solver = aco(ds32, heuristic, n_ants=plan['ants'])
    trace, routes = [], {}
    switch, hit_time = None, None
    best, elapsed = float('inf'), 0.
    while elapsed < CAP:
        completed = len(trace)
        should_switch = ((group == PRIMARY and completed == plan['switch_iterations'])
                         or (group == PREVIOUS and completed and elapsed >= plan['switch_seconds']))
        if switch is None and should_switch:
            before = time.perf_counter()-start
            solver.heuristic = base.build_heuristic(ds, score, 'A', plan)
            switch = {'started_seconds': before, 'finished_seconds': time.perf_counter()-start,
                      'first_iteration': completed + 1}
        cost = float(solver.run(1))
        assert math.isfinite(cost) and cost > 0
        if cost < best:
            routes[str(completed + 1)] = solver.shortest_path.tolist()
            best = cost
        elapsed = time.perf_counter()-start
        trace.append({'iteration': completed + 1, 'objective': cost,
                      'route_key': next(reversed(routes)), 'seconds': elapsed})
        if hit_time is None and elapsed <= CAP and cost <= ref['target']:
            hit_time = elapsed
    snapshots = {key: next((r for r in reversed(trace) if r['seconds'] <= limit), None)
                 for key, limit in CUTS.items()}
    for row in [*filter(None, snapshots.values()), trace[-1]]:
        base.audit_route(routes[row['route_key']], row['objective'], ds32)
    return {'trace': trace, 'routes': routes, 'snapshots': snapshots, 'switch': switch,
            'seconds': elapsed, 'hit_seconds': hit_time if hit_time is not None else CAP,
            'hit': hit_time is not None, 'failure': snapshots['2s'] is None,
            'gap': {key: gap(row['objective'], ref['baseline']) if row else None
                    for key, row in snapshots.items()}}


def interruption():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def check_pause():
    reason = interruption()
    if reason:
        raise InterruptedError(reason)


def save_block(path, row):
    write(path, {'row': row, 'sha256': digest_object(row)})


def load_block(path, identity, group_check=False):
    wrapper = read(path)
    row = wrapper['row']
    if (wrapper['sha256'] != digest_object(row) or row['identity'] != identity
            or (group_check and (row['reason'] is not None or set(row['records']) != set(GROUPS)))):
        raise RuntimeError(f'Invalid checkpoint: {path}')
    return row


def get_reference(folder, case, seed, points, models, solve, aco, plan):
    path = folder / 'references' / f'{case["id"]}_{seed}.json'
    identity = {'map': case['id'], 'seed': seed, 'coordinate_sha256': case['coordinate_sha256'],
                'protocol_sha256': sha(PLAN)}
    if path.exists():
        row = load_block(path, identity)
    else:
        check_pause()
        baseline = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        target = solve(points, seed+plan['target_seed_offset'], models['SO_05'], aco,
                       max_iterations=plan['target_iterations'])
        row = {'identity': identity, 'baseline': baseline['trace'][-1]['objective'],
               'target': target['trace'][-1]['objective']}
        save_block(path, row)
    return row, {**identity, 'reference_sha256': sha(path)}


def measure_block(folder, stem, identity, ref, points, seed, score, aco, plan, interrupt_test=False):
    final = folder / 'timing' / f'{stem}.json'
    if final.exists():
        return load_block(final, identity, group_check=True)
    for attempt in range(plan['attempt_limit']):
        check_pause()
        path = folder / 'attempts' / f'{stem}_{attempt:02d}.json'
        if path.exists():
            row = load_block(path, identity)
            if row['reason'] is None:
                row = load_block(path, identity, group_check=True)
                break
            continue
        order = list(GROUPS)
        random.Random(seed+17*attempt).shuffle(order)
        row = {'identity': identity, 'order': order, 'attempt': attempt,
               'records': {}, 'reason': 'interrupted_before_completion'}
        save_block(path, row)
        for group in order:
            if interruption():
                row['reason'] = interruption()
                break
            first = base.monitor.ticks()
            started = time.perf_counter()
            try:
                result = timed(points, seed, score, aco, group, ref, plan)
            except (ValueError, RuntimeError) as error:
                result = {'failure': True, 'error': repr(error), 'gap': dict.fromkeys(CUTS),
                          'hit': False, 'hit_seconds': CAP, 'seconds': time.perf_counter()-started,
                          'switch': None, 'snapshots': dict.fromkeys(CUTS)}
            last = base.monitor.ticks()
            busy = 1 - (last[0]-first[0])/max(1, last[1]-first[1])
            result['cpu_busy'] = busy
            row['records'][group] = result
            reason = interruption()
            if reason or busy > plan['cpu_limit'] or interrupt_test:
                row['reason'] = reason or ('system_cpu' if busy > plan['cpu_limit'] else 'acceptance_pause')
                break
            save_block(path, row)
        if len(row['records']) == len(GROUPS) and row['reason'] == 'interrupted_before_completion':
            row['reason'] = None
        save_block(path, row)
        if row['reason'] is None:
            break
        if row['reason'] != 'system_cpu':
            raise InterruptedError(row['reason'])
        print(f'{stem}: system CPU retry {attempt + 1}', flush=True)
        time.sleep(2)
    else:
        raise RuntimeError(f'Could not obtain a valid timing block for {stem}')
    save_block(final, row)
    return row


def collect(case, seed, data, models, solve, aco, plan, folder, interrupt_test=False):
    points = data[case['id']]
    assert base.fingerprint(points) == case['coordinate_sha256']
    score = models[base.REFERENCE]
    stem = f'{case["id"]}_{seed}'
    ref, identity = get_reference(folder, case, seed, points, models, solve, aco, plan)
    row = measure_block(folder, stem, identity, ref, points, seed, score, aco, plan, interrupt_test)
    path = folder / 'mechanism' / f'{stem}.json'
    if path.exists():
        fixed = load_block(path, identity)
    else:
        check_pause()
        fixed = {'identity': identity,
                 **mechanism(points, seed, score, aco, ref, plan, audit=folder.name == 'acceptance')}
        save_block(path, fixed)
    return row, fixed


def acceptance(data, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    result = folder / 'verified.json'
    if result.exists():
        assert read(result)['protocol_sha256'] == sha(PLAN)
        return
    for child in ('references', 'timing', 'attempts', 'mechanism'):
        (folder / child).mkdir(exist_ok=True, parents=True)
    case = plan['smoke']
    seed1, seed2 = case['solver_seeds'][:2]
    first = folder / 'timing' / f'{case["id"]}_{seed1}.json'
    partial = folder / 'paused.json'
    collect(case, seed1, data, models, solve, aco, plan, folder)
    if not partial.exists():
        try:
            collect(case, seed2, data, models, solve, aco, plan, folder, interrupt_test=True)
        except InterruptedError as error:
            if str(error) != 'acceptance_pause':
                raise
            write(partial, {'complete_block_sha256': sha(first)})
            raise
        raise RuntimeError('Expected the acceptance interruption')
    assert sha(first) == read(partial)['complete_block_sha256']
    second, _ = collect(case, seed2, data, models, solve, aco, plan, folder)
    paused = [p for p in (folder / 'attempts').glob(f'{case["id"]}_{seed2}_*.json')
              if read(p)['row']['reason'] == 'acceptance_pause']
    assert paused and len(read(paused[-1])['row']['records']) == 1
    assert sha(first) == read(partial)['complete_block_sha256']
    a = base.trajectory(data[case['id']], seed1, models[base.REFERENCE], ('A',), 0, 1,
                        aco, plan, fixed=3)
    item = read(first)['row']
    assert [r['objective'] for r in a['trace']] == [
        r['objective'] for r in item['records']['A']['trace'][:3]]
    entries = [item, second]
    assert all(r['records'][PRIMARY]['switch']['first_iteration'] == 25 for r in entries)
    assert all(r['records'][PREVIOUS]['switch']['started_seconds'] >= 1 for r in entries)
    write(result, {'protocol_sha256': sha(PLAN), 'complete_block_sha256': sha(first),
                   'partial_attempt': str(paused[-1]), 'replacement_attempt': second['attempt'],
                   'A_equal_to_previous_runner': True, 'restored_B_equals_uninterrupted_B': True,
                   'switch_before_iteration_25': True})


def csv_atomic(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export_rows(timing, fixed):
    table = []
    for block in timing:
        info = {k: block['identity'][k] for k in ('map', 'seed')}
        info['distribution'] = '_'.join(info['map'].split('_')[2:-1])
        for group, row in block['records'].items():
            switch = row['switch'] or {}
            item = {**info, 'group': group, 'Q': row['gap']['2s'], 'F': row['gap']['5.09s'],
                    'gap_3.5s': row['gap']['3.5s'], 'T': row['hit_seconds'], 'H': int(row['hit']),
                    'failure': row['failure'], 'cpu_busy': row['cpu_busy'],
                    'switch_start': switch.get('started_seconds'), 'switch_end': switch.get('finished_seconds'),
                    'switch_iteration': switch.get('first_iteration')}
            item.update({f'iteration_{key}': (snap or {}).get('iteration')
                         for key, snap in row['snapshots'].items()})
            table.append(item)
    csv_atomic(OUT / 'timing_per_seed.csv', table)
    csv_atomic(OUT / 'mechanism_per_seed.csv',
               [{**{k: r['identity'][k] for k in ('map', 'seed')}, **r['gaps'],
                 'M1': r['M1'], 'M2': r['M2']} for r in fixed])


def stats(measurement, draws, denominator=None, tail=.025):
    if not np.isfinite(measurement).all():
        return None
    value = measurement.mean()
    samples = measurement[draws].mean(axis=1)
    if denominator is not None:
        if not np.isfinite(denominator).all() or denominator.min() <= 0:
            return None
        value /= denominator.mean()
        samples /= denominator[draws].mean(axis=1)
    return {'estimate': float(value), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
            'adjusted_lower': float(np.quantile(samples, tail)),
            'adjusted_upper': float(np.quantile(samples, 1 - tail))}


def analyze(timing, fixed, plan):
    starts = [r['identity'] for r in timing]
    assert starts == [r['identity'] for r in fixed] and len(starts) == 128
    timing_lookup = {(r['identity']['map'], r['identity']['seed']): r for r in timing}
    fixed_lookup = {(r['identity']['map'], r['identity']['seed']): r for r in fixed}
    cases = plan['cases']
    keys = [[(c['id'], seed) for seed in c['solver_seeds']] for c in cases]
    draws = base.bootstrap(cases, plan)
    by_dist = {d: np.array([c['dist'] == d for c in cases]) for d in base.DIST}
    mech = {}
    for label in ('M1', 'M2'):
        values = np.array([[fixed_lookup[k][label] for k in group] for group in keys]).mean(axis=1)
        estimates = stats(values, draws, tail=plan['mechanism_tail'])
        mech[label] = {**estimates, 'supported': estimates['adjusted_upper'] < 0,
                       'by_distribution': {d: float(values[mask].mean()) for d, mask in by_dist.items()},
                       'maps_improved': int(sum(values < 0))}
    mech['mean_gaps'] = {key: float(np.mean([r['gaps'][key] for r in fixed]))
                         for key in ('A24', 'B24', 'switch_to_A', 'continue_B')}

    def values(group, func):
        matrix = [[func(timing_lookup[k]['records'][group]) for k in key] for key in keys]
        return np.asarray(matrix, dtype=float).mean(axis=1)

    def metric(group, measure):
        if measure == 'T':
            return values(group, lambda r: r['hit_seconds'])
        if measure == 'H':
            return values(group, lambda r: r['hit'])
        label = '2s' if measure == 'Q' else '5.09s'
        return values(group, lambda r: r['gap'][label])

    def contrast(candidate, control):
        output = {}
        for measure in ('Q', 'T', 'F', 'H'):
            c = metric(candidate, measure)
            b = metric(control, measure)
            result = stats(c, draws, b, plan['timing_tail']) if measure == 'T' else (
                stats(c-b, draws, tail=plan['timing_tail']))
            if result is not None:
                result['by_distribution'] = {d: float(c[m].mean()/b[m].mean() if measure == 'T'
                                                       else (c[m]-b[m]).mean()) for d, m in by_dist.items()}
            output[measure] = result
        hits = [(r['records'][candidate]['hit'], r['records'][control]['hit']) for r in timing]
        output['hit_pairs'] = {name: hits.count(pair) for name, pair in (
            ('both', (True, True)), ('control_only', (False, True)), ('candidate_only', (True, False)),
            ('neither', (False, False)))}
        return output

    overall = {}
    for group in GROUPS:
        records = [r['records'][group] for r in timing]
        means = {key: float(metric(group, key).mean()) if np.isfinite(metric(group, key)).all() else None
                 for key in ('Q', 'T', 'F', 'H')}
        switches = [r['switch'] for r in records if r['switch']]
        overall[group] = {**means, 'hits': sum(r['hit'] for r in records),
                          'failures': sum(r['failure'] for r in records),
                          'switches': len(switches),
                          'switch_iteration_range': ([min(s['first_iteration'] for s in switches),
                                                      max(s['first_iteration'] for s in switches)]
                                                     if switches else None)}
    primary = contrast(PRIMARY, 'A')
    second = contrast(PRIMARY, PREVIOUS)
    gates = {}
    for key, threshold in plan['thresholds'].items():
        r = primary[key]
        if r is None:
            gates[key] = 'missing'
            continue
        if key == 'H':
            point_ok, interval_ok = r['estimate'] >= threshold, r['adjusted_lower'] >= threshold
        elif key == 'Q':
            point_ok, interval_ok = r['estimate'] <= threshold, r['adjusted_upper'] < 0
        else:
            point_ok, interval_ok = r['estimate'] <= threshold, r['adjusted_upper'] <= threshold
        gates[key] = 'pass' if point_ok and interval_ok else ('uncertain' if point_ok else 'point_missed')
    pass_primary = all(v == 'pass' for v in gates.values()) and not (
        overall[PRIMARY]['failures'] or overall['A']['failures'])
    attempts = [read(p)['row'] for p in (OUT / 'attempts').glob('*.json')]
    reasons = [a['reason'] for a in attempts if a['reason'] is not None]
    max_cpu = max(r['cpu_busy'] for block in timing for r in block['records'].values())
    assert max_cpu <= plan['cpu_limit']
    return {'api_calls': 0, 'maps': len(cases), 'seeds_per_map': 4, 'mechanism_blocks': len(fixed),
            'timing_blocks': len(timing), 'timing_records': len(timing)*len(GROUPS),
            'mechanism': mech, 'timing': overall, 'primary_contrast': primary, 'primary_gates': gates,
            'primary_pass': pass_primary, 'versus_one_second': second,
            'full_B_versus_A': contrast('B', 'A'), 'one_second_versus_A': contrast(PREVIOUS, 'A'),
            'invalid_attempts': {reason: reasons.count(reason) for reason in sorted(set(reasons))},
            'maximum_valid_cpu_busy': max_cpu, 'mechanism_seconds': sum(r['seconds'] for r in fixed),
            'candidate_seconds_including_recorded_retries':
                sum(r['seconds'] for a in attempts for r in a['records'].values())}


def write_report(summary):
    mech = summary['mechanism']
    lines = ['# TSP400 近邻规则切换实验', '',
             f'32 张新地图，每张 4 个求解种子。正式计时 {summary["timing_records"]} 条，'
             f'机制诊断 {summary["mechanism_blocks"]} 组。API 调用 0 次。', '',
             '## 早期收益与后半程', '']
    for key, title in [('M1', '第 24 次的 B 减 A'), ('M2', '同状态切换减继续 B，第 48 次')]:
        r = mech[key]
        lines.append(f'- {title}。gap 差 {r["estimate"]:+.3f} 个百分点，'
                     f'95% 区间 [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}]。'
                     f'{"得到支持" if r["supported"] else "证据不足"}。')
    lines += ['', '## 四组端到端计时', '', '| 方案 | 2 秒 gap | 达标秒数 | 5.09 秒 gap | 命中数 |',
              '|---|---:|---:|---:|---:|']
    for group, r in summary['timing'].items():
        v = [f'{r[k]:.3f}' if r[k] is not None else '缺失' for k in ('Q', 'T', 'F')]
        lines.append(f'| {group} | {v[0]} | {v[1]} | {v[2]} | {r["hits"]}/128 |')
    lines.extend(['', '主要对照为 B24→A 对 A。' +
                  ('四项质量档条件同时满足。' if summary['primary_pass'] else '未达到预设质量档标准。'),
                  '', '| 指标 | 差值或时间比 | 双侧 95% 区间 | 校正后的判定界限 | 判定 |',
                  '|---|---:|---:|---:|---|'])
    gate_names = {'pass': '通过', 'uncertain': '证据不足', 'point_missed': '点估计未达标', 'missing': '缺失'}
    for key in ('Q', 'T', 'F', 'H'):
        item = summary['primary_contrast'][key]
        gate = gate_names[summary['primary_gates'][key]]
        if item is None:
            lines.append(f'| {key} | 缺失 | 缺失 | 缺失 | {gate} |')
            continue
        scale = 100 if key == 'H' else 1
        low, high = (v*scale for v in item['ci95'])
        side = item['adjusted_lower' if key == 'H' else 'adjusted_upper']*scale
        lines.append(f'| {key} | {item["estimate"]*scale:.4f} | [{low:.4f}, {high:.4f}] | {side:.4f} | {gate} |')
    lines += ['', 'Q、F、H 的差值用百分点，T 用比值。', '', '### 相对 1 秒切换', '']
    for key in ('Q', 'T', 'F', 'H'):
        item = summary['versus_one_second'][key]
        if item is not None:
            scale = 100 if key == 'H' else 1
            low, high = (x*scale for x in item['ci95'])
            lines.append(f'- {key} 为 {item["estimate"]*scale:.4f}，95% 区间 [{low:.4f}, {high:.4f}]。')
    failures = sum(x['failures'] for x in summary['timing'].values())
    lines += ['', f'正式计时中的算法失败 {failures} 条。作废或中断的配对块及原因已登记在汇总。'
              f'会话累计 {summary["session_seconds"]/60:.1f} 分钟。']
    tmp = OUT / '结论.tmp'
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    tmp.replace(OUT / '结论.md')


def run(mode):
    if mode == 'resume' and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    state_path = OUT / 'state.json'
    state = read(state_path) if state_path.exists() else {}
    if state.get('status') == 'completed':
        print('Completed previously. All result files retained.', flush=True)
        return
    started = time.perf_counter()
    elapsed_before = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    previous = base.previous
    previous.engine.source = previous.source
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in plan['references']}
    folder = OUT
    for child in ('references', 'timing', 'attempts', 'mechanism'):
        (folder / child).mkdir(exist_ok=True)
    timing, fixed = [], []
    try:
        with np.load(DATA, allow_pickle=False) as data:
            acceptance(data, models, solve, aco, plan)
            order = plan['cases'].copy()
            random.Random(plan['map_order_seed']).shuffle(order)
            for case in order:
                for seed in case['solver_seeds']:
                    row, paired = collect(case, seed, data, models, solve, aco, plan, folder)
                    timing.append(row)
                    fixed.append(paired)
                    n = len(fixed)
                    write(state_path, {'status': 'running', 'blocks': n, 'total': 128, 'api_calls': 0})
                    if n == 1 or n % 4 == 0:
                        print(f'{n}/128 paired blocks: {case["id"]}', flush=True)
        summary = analyze(timing, fixed, plan)
        summary['session_seconds'] = elapsed_before + time.perf_counter()-started
        export_rows(timing, fixed)
        write(OUT / 'summary.json', summary)
        write_report(summary)
        write(state_path, {'status': 'completed', 'blocks': len(timing), 'total': 128, 'api_calls': 0})
    except InterruptedError as error:
        write(state_path, {'status': 'paused', 'blocks': len(fixed), 'total': 128,
                           'reason': str(error), 'api_calls': 0})
        print(f'Paused: {error}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Resume the frozen experiment')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run('resume' if args.resume else 'start')
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
