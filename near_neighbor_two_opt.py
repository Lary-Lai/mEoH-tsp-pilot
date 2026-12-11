"""Staged zero-API test of bounded, output-only 2-opt on TSP400."""

import argparse
from collections import Counter
from itertools import permutations
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import near_neighbor_speed_confirmation as prior
import numpy as np
import torch

runner, base = prior.runner, prior.base
read, write, sha = runner.read, runner.write, runner.sha
save_block, load_block = runner.save_block, runner.load_block
CAP, CUTS = runner.CAP, runner.CUTS
OUT = prior.OUT.parent / '20261203_B构造与2opt质量对照'
PLAN = OUT / 'protocol.json'
DATA = OUT / 'cases.npz'
DESIGN = runner.HERE / '实验流程设计_近邻构造与2opt路线改进_20261203.txt'
ARMS = ('A', 'B', 'C')
SIZES = {'development': 16, 'confirmation': 32}


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(prior.PLAN)
    base.timing.verify(old)
    manifest = base.timing.datasets(DATA, {'repair_smoke': 1, **{k: n//4 for k, n in SIZES.items()}},
                                    7626120300)
    rng = random.Random(1846120303)
    cases = [c for group in manifest.values() for c in group]
    with np.load(DATA, allow_pickle=False) as data:
        for index, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = base.fingerprint(data[case['id']])
            case['solver_seeds'] = [1846120400 + index*19 + offset for offset in range(4)]
    hashes = {c['coordinate_sha256'] for c in cases}
    assert len(hashes) == len(cases) == 52
    archives = [Path(p) for p in old['deduplicated_against']] + [prior.DATA]
    for path in archives:
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    array = archive[key]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in hashes for p in array.reshape(-1, 400, 2)), path
    orders = list(permutations(ARMS))
    for split in manifest.values():
        for distribution in base.DIST:
            maps = [case for case in split if case['dist'] == distribution]
            count = len(maps)*4
            rotated = [ARMS[i:] + ARMS[:i] for i in range(3)]
            rng.shuffle(rotated)
            assignments = orders*(count//6) + (rotated + rotated)[:count%6]
            rng.shuffle(assignments)
            for index, case in enumerate(maps):
                case['blocks'] = [{'seed': seed, 'order': list(assignment)}
                                  for seed, assignment in zip(case['solver_seeds'],
                                                              assignments[index*4:index*4+4])]
            for arm in ARMS:
                counts = [sum(order[i] == arm for order in assignments) for i in range(3)]
                assert max(counts)-min(counts) <= 1
        rng.shuffle(split)
    files = [*map(Path, old['files']), prior.PLAN, prior.DATA, Path(__file__), DESIGN, DATA]
    plan = {'files': {str(p): sha(p) for p in files}, 'maps': manifest,
            'deduplicated_against': list(map(str, archives)), 'references': old['references'],
            'arms': {'A': 'TUNE_4_10', 'B': 'A with frozen near-neighbor weighting',
                     'C': 'B with one bounded output-only 2-opt attempt per new ACO best'},
            'pairs_per_repair': 256, 'repair_seed_suffix': 2203, 'accept_epsilon': 1e-9,
            'order_seed': 1846120303, 'bootstrap_seed': 1846120319, 'bootstrap_draws': 20000,
            'thresholds': {'Q': -.25, 'F': .25, 'H': -.05, 'R_BC': .90}, 'tail': .0125,
            'api_calls': 0, 'seeds_per_map': 4,
            **{key: old[key] for key in ('neighbors', 'far_multiplier', 'ants', 'deadlines', 'cpu_limit',
                                         'attempt_limit', 'baseline_iterations', 'target_iterations',
                                         'target_seed_offset', 'versions')}}
    write(PLAN, plan)
    return plan


def sample_pairs(n, count, rng):
    available = n*(n-3)//2
    if available <= count:
        return [(i, j) for i in range(n) for j in range(i+2, n) if (i, j) != (0, n-1)]
    chosen = set()
    while len(chosen) < count:
        batch = rng.integers(n, size=(2*(count-len(chosen)), 2))
        for left, right in batch.tolist():
            i, j = min(left, right), max(left, right)
            if j > i+1 and (i, j) != (0, n-1):
                chosen.add((i, j))
                if len(chosen) == count:
                    break
    return sorted(chosen)


def closed_length(matrix, route):
    return float(np.sum(matrix[route, np.roll(route, 1)], dtype=np.float64))


def changes(matrix, route, pairs):
    i, j = np.asarray(pairs).T
    a, b = route[i], route[i+1]
    c, d = route[j], route[(j+1) % len(route)]
    return (matrix[a, c].astype(np.float64) + matrix[b, d]
            - matrix[a, b] - matrix[c, d])


def repair(solver, route, native_cost, rng, plan):
    matrix = solver.distances.numpy()
    pairs = sample_pairs(len(route), plan['pairs_per_repair'], rng)
    info = {'evaluated': len(pairs), 'accepted': False}
    if not pairs:
        return info, None
    route = np.asarray(route, dtype=np.int64)
    deltas = changes(matrix, route, pairs)
    index = int(np.argmin(deltas))
    i, j = pairs[index]
    info.update(pair=[i, j], predicted_delta=float(deltas[index]))
    if deltas[index] >= 0:
        return info, None
    candidate = route.copy()
    candidate[i+1:j+1] = route[i+1:j+1][::-1]
    improvement = closed_length(matrix, route) - closed_length(matrix, candidate)
    assert np.array_equal(np.sort(candidate), np.arange(len(route)))
    # Match ACO.gen_path_costs, including torch's float32 reduction.
    path = torch.from_numpy(candidate)[None, :]
    cost = float(solver.distances[path, torch.roll(path, 1, dims=1)].sum(dim=1)[0])
    info.update(improved_length=improvement, repaired_length64=closed_length(matrix, candidate),
                native_improvement=native_cost-cost)
    if improvement <= plan['accept_epsilon'] or cost >= native_cost:
        return info, None
    info['accepted'] = True
    return info, (cost, candidate.tolist())


def score_events(events, trace, ref):
    snapshots = {key: next((event for event in reversed(events) if event['seconds'] <= seconds), None)
                 for key, seconds in CUTS.items()}
    hit = next((event for event in events
                if event['seconds'] <= CAP and event['objective'] <= ref['target']), None)
    iterations = {key: sum(step['seconds'] <= seconds for step in trace) for key, seconds in CUTS.items()}
    return {'snapshots': snapshots, 'hit': hit is not None, 'hit_event': hit,
            'hit_seconds': hit['seconds'] if hit else CAP, 'iterations_at': iterations,
            'failure': snapshots['2s'] is None,
            'gap': {key: runner.gap(e['objective'], ref['baseline']) if e else None
                    for key, e in snapshots.items()}}


def trajectory(points, seed, score, aco, arm, ref, plan, fixed=None):
    runner.seed_all(seed)
    start = time.perf_counter()
    distances = runner.distances(points)
    ds32 = distances.astype(np.float32)
    matrix = base.build_heuristic(distances, score, 'A' if arm == 'A' else 'B', plan)
    solver = aco(ds32, matrix, n_ants=plan['ants'])
    rng = np.random.default_rng(np.random.SeedSequence([seed, plan['repair_seed_suffix']])) if arm == 'C' else None
    trace, events, repairs, routes = [], [], [], {}
    raw_best = published = float('inf')
    elapsed = 0.
    while (len(trace) < fixed if fixed is not None else elapsed < CAP):
        ordinal = len(trace)+1
        cost = float(solver.run(1))
        if not math.isfinite(cost) or cost <= 0:
            raise FloatingPointError(f'Invalid trajectory cost {cost}')
        new = cost < raw_best
        raw_best = cost
        if new:
            raw_name = f'{ordinal}:raw'
            routes[raw_name] = solver.shortest_path.tolist()
        elapsed = time.perf_counter() - start
        trace.append({'iteration': ordinal, 'objective': cost, 'route_key': raw_name, 'seconds': elapsed})
        if cost < published:
            events.append({**trace[-1], 'source': 'raw'})
            published = cost
        if fixed is None and elapsed >= CAP:
            break
        if arm == 'C' and new:
            repair_start = time.perf_counter()
            details, improved = repair(solver, routes[raw_name], cost, rng, plan)
            contribution = improved is not None and improved[0] < published
            if improved is not None:
                repaired_name = f'{ordinal}:repair'
                routes[repaired_name] = improved[1]
            elapsed = time.perf_counter()-start
            repairs.append({**details, 'iteration': ordinal, 'seconds': elapsed,
                            'duration': elapsed-(repair_start-start), 'published': contribution})
            if contribution:
                published = improved[0]
                events.append({'iteration': ordinal, 'objective': published, 'route_key': repaired_name,
                               'seconds': elapsed, 'source': 'repair'})
        if fixed is not None:
            trace[-1]['pheromone_sha256'] = base.hashlib.sha256(solver.pheromone.numpy().tobytes()).hexdigest()
    for event in events:
        base.audit_route(routes[event['route_key']], event['objective'], ds32)
    return {'trace': trace, 'events': events, 'repairs': repairs, 'routes': routes, 'seconds': elapsed,
            **score_events(events, trace, ref)}


def pause_reason():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def checked_pair(row, order):
    assert row['reason'] is None and set(row['records']) == set(ARMS) and row['order'] == order
    return row


def measure(folder, case, block, archive, models, solve, aco, plan, resume_test=False):
    points = archive[case['id']]
    assert base.fingerprint(points) == case['coordinate_sha256']
    seed, order = block['seed'], block['order']
    stem = f'{case["id"]}_{seed}'
    tag = {'map': case['id'], 'dist': case['dist'], 'seed': seed,
           'coordinate_sha256': case['coordinate_sha256'], 'protocol_sha256': sha(PLAN)}
    ref_path = folder / 'references' / f'{stem}.json'
    final = folder / 'raw' / f'{stem}.json'
    if ref_path.exists():
        ref = load_block(ref_path, tag)
    else:
        if reason := pause_reason():
            raise InterruptedError(reason)
        b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        goal = solve(points, seed+plan['target_seed_offset'], models['SO_05'], aco,
                     max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'],
               'target': goal['trace'][-1]['objective']}
        assert all(math.isfinite(ref[key]) and ref[key] > 0 for key in ('baseline', 'target'))
        save_block(ref_path, ref)
    identity = {**tag, 'reference_sha256': sha(ref_path)}
    if final.exists():
        return checked_pair(load_block(final, identity), order)
    for attempt in range(plan['attempt_limit']):
        if reason := pause_reason():
            raise InterruptedError(reason)
        path = folder / 'attempts' / f'{stem}_{attempt:02}.json'
        if path.exists():
            row = load_block(path, identity)
            if row['reason'] is None:
                break
            continue
        row = {'identity': identity, 'order': order, 'reference': ref, 'records': {},
               'reason': 'incomplete', 'attempt': attempt}
        save_block(path, row)
        for arm in order:
            if reason := pause_reason():
                row['reason'] = reason
                break
            first = base.monitor.ticks()
            start = time.perf_counter()
            try:
                result = trajectory(points, seed, models[base.REFERENCE], aco, arm, ref, plan)
            except FloatingPointError as exc:
                result = {**score_events([], [], ref), 'trace': [], 'events': [], 'repairs': [], 'routes': {},
                          'error': str(exc), 'seconds': time.perf_counter()-start}
            last = base.monitor.ticks()
            busy = 1 - (last[0]-first[0])/max(1, last[1]-first[1])
            row['records'][arm] = {**result, 'cpu_busy': busy}
            reason = pause_reason()
            if reason or busy > plan['cpu_limit'] or resume_test:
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
        print(f'{stem}: CPU retry {attempt+1}', flush=True)
        time.sleep(2)
    else:
        raise RuntimeError(f'Could not obtain a valid block for {stem}')
    checked_pair(row, order)
    save_block(final, row)
    return row


def verify_repairs(case, points, models, aco, plan):
    # Crossing tour 0,1,2,3 in this coordinate order.
    square = runner.distances(np.array([[0., 0.], [1., 1.], [0., 1.], [1., 0.]])).astype(np.float32)
    route = np.arange(4)
    rng = np.random.default_rng(7)
    pairs = sample_pairs(4, 256, rng)
    assert pairs == [(0, 2), (1, 3)]
    sp = aco(square, np.ones_like(square), n_ants=12)
    info, best = repair(sp, route, closed_length(square, route), rng, plan)
    assert info['accepted'] and info['pair'] == [0, 2] and best == (4., [0, 2, 1, 3])
    assert repair(sp, best[1], 4., rng, plan)[1] is None
    matrix = runner.distances(points).astype(np.float32)
    route = rng.permutation(len(points))
    picked = sample_pairs(len(points), 256, rng)
    assert len(set(picked)) == 256 and all(j > i+1 and (i, j) != (0, len(points)-1) for i, j in picked)
    for pair, delta in zip(picked, changes(matrix, route, picked)):
        i, j = pair
        exchanged = route.copy()
        exchanged[i+1:j+1] = route[i+1:j+1][::-1]
        assert abs(closed_length(matrix, exchanged)-closed_length(matrix, route)-delta) < 1e-9
    score = models[base.REFERENCE]
    seed = case['blocks'][0]['seed']
    ref = {'target': 0, 'baseline': 1}
    results = {arm: trajectory(points, seed, score, aco, arm, ref, plan, fixed=48) for arm in ARMS}
    def raw(r):
        return [(x['objective'], r['routes'][x['route_key']]) for x in r['trace']]
    for arm in ('A', 'B'):
        previous = base.trajectory(points, seed, score, (arm,), 0, 1, aco, plan, fixed=48)
        assert raw(previous) == raw(results[arm])
    b, c = (results[arm] for arm in ('B', 'C'))
    assert raw(b) == raw(c)
    assert [r['pheromone_sha256'] for r in b['trace']] == [r['pheromone_sha256'] for r in c['trace']]
    expected_triggers = [r['iteration'] for i, r in enumerate(c['trace'])
                         if i == 0 or r['objective'] < c['trace'][i-1]['objective']]
    assert [r['iteration'] for r in c['repairs']] == expected_triggers
    for step in b['trace']:
        assert min(e['objective'] for e in c['events'] if e['iteration'] <= step['iteration']) <= step['objective']
    events = [{'seconds': 1.9, 'objective': 12, 'source': 'raw'},
              {'seconds': 2.1, 'objective': 9, 'source': 'repair'},
              {'seconds': CAP+.01, 'objective': 7, 'source': 'repair'}]
    for target, expected in [(13, (True, 1.9)), (10, (True, 2.1)), (8, (False, CAP))]:
        result = score_events(events, [], {'target': target, 'baseline': 20.})
        assert (result['hit'], result['hit_seconds']) == expected
        assert result['snapshots']['2s'] == events[0] and result['snapshots']['5.09s'] == events[1]
    return {'tested_iterations': 48, 'raw_and_pheromone_match': True, 'triggers': expected_triggers,
            'sampled_pairs_audited': [list(pair) for pair in picked], 'event_cutoff_verified': True}


def acceptance(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    result = folder / 'verified.json'
    if result.exists():
        assert read(result)['protocol_sha256'] == sha(PLAN)
        return
    prior.folders(folder)
    case = plan['maps']['repair_smoke'][0]
    evidence = folder / 'repair_checks.json'
    if not evidence.exists():
        write(evidence, verify_repairs(case, archive[case['id']], models, aco, plan))
    first, second = case['blocks'][:2]
    measure(folder, case, first, archive, models, solve, aco, plan)
    complete_path = folder / 'raw' / f'{case["id"]}_{first["seed"]}.json'
    marker = folder / 'paused.json'
    if not marker.exists():
        try:
            measure(folder, case, second, archive, models, solve, aco, plan, resume_test=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'completed_sha256': sha(complete_path)})
            raise
        raise AssertionError('Acceptance was expected to interrupt within a block')
    resumed = measure(folder, case, second, archive, models, solve, aco, plan)
    assert read(marker)['completed_sha256'] == sha(complete_path)
    partials = [read(p)['row'] for p in sorted((folder / 'attempts').glob('*.json'))
                if read(p)['row']['reason'] == 'acceptance_pause']
    assert len(partials) == 1 and len(partials[0]['records']) == 1
    assert resumed['order'] == partials[0]['order'] and resumed['attempt'] > partials[0]['attempt']
    write(result, {'protocol_sha256': sha(PLAN), 'completed_sha256': sha(complete_path),
                   'replacement_attempt': resumed['attempt'], 'repair_checks_sha256': sha(evidence)})


def summarize(split, blocks, plan):
    cases = plan['maps'][split]
    assert len(blocks) == len(cases)*4
    table, hits = [], Counter()
    for block in blocks:
        tag = {k: block['identity'][k] for k in ('map', 'dist', 'seed')}
        records, ref = block['records'], block['reference']
        b_hit, c_hit = [records[arm]['hit'] for arm in ('B', 'C')]
        hits['both' if b_hit and c_hit else 'B_only' if b_hit else 'C_only' if c_hit else 'neither'] += 1
        for arm, rec in records.items():
            calculated = score_events(rec['events'], rec['trace'], ref)
            assert all(rec[k] == v for k, v in calculated.items())
            assert rec['cpu_busy'] <= plan['cpu_limit']
            for event in rec['events']:
                assert event['route_key'] in rec['routes']
            hit = rec['hit_event'] or {}
            count = [(label, rec['iterations_at'][label]) for label in CUTS]
            repairs = rec['repairs']
            table.append({**tag, 'arm': arm, 'position': block['order'].index(arm)+1,
                          'baseline': ref['baseline'], 'target': ref['target'],
                          'Q': rec['gap']['2s'], 'Q3_5': rec['gap']['3.5s'], 'F': rec['gap']['5.09s'],
                          'T': rec['hit_seconds'], 'H': int(rec['hit']), 'failure': rec['failure'],
                          'hit_source': hit.get('source'), 'hit_iteration': hit.get('iteration'),
                          'cpu_busy': rec['cpu_busy'], **{f'iterations_{k}': v for k, v in count},
                          'repair_triggers': len(repairs), 'repair_pairs': sum(m['evaluated'] for m in repairs),
                          'repair_accepts': sum(m['accepted'] for m in repairs),
                          'repair_published': sum(m['published'] and m['seconds'] <= CAP for m in repairs),
                          'repair_seconds': sum(m['duration'] for m in repairs)})
    runner.csv_atomic(OUT / split / 'per_seed.csv', table)
    keys = {(r['map'], r['seed'], r['arm']): r for r in table}
    assert len(keys) == len(table) == len(blocks)*3
    draws = base.bootstrap(cases, plan)
    vectors, overall = {}, {}
    for arm in ARMS:
        own = [r for r in table if r['arm'] == arm]
        vectors[arm] = {k: np.array([[keys[c['id'], b['seed'], arm][k] for b in c['blocks']]
                                     for c in cases], dtype=float).mean(axis=1) for k in ('Q', 'T', 'F', 'H')}
        overall[arm] = {k: float(v.mean()) if np.isfinite(v).all() else None for k, v in vectors[arm].items()}
        overall[arm].update(hits=sum(r['H'] for r in own), failures=sum(r['failure'] for r in own),
                            mean_iterations_2s=float(np.mean([r['iterations_2s'] for r in own])),
                            mean_iterations_cap=float(np.mean([r['iterations_5.09s'] for r in own])))
    b, c = vectors['B'], vectors['C']
    tail = plan['tail']
    metrics = {k: runner.stats(c[k]-b[k], draws, tail=tail) for k in ('Q', 'F', 'H')}
    metrics['R_BC'] = runner.stats(b['T'], draws, c['T'], tail)
    reverse = runner.stats(c['T'], draws, b['T'])
    limits = plan['thresholds']
    checks = {}
    is_holdout = split == 'confirmation'
    for key, r in metrics.items():
        if r is None:
            checks[key] = False
        elif key == 'H':
            checks[key] = r['estimate'] >= limits[key] and (not is_holdout or r['adjusted_lower'] >= limits[key])
        else:
            upper = 0 if key == 'Q' else 1 if key == 'R_BC' else limits[key]
            within = r['adjusted_upper'] <= upper if key == 'F' else r['adjusted_upper'] < upper
            checks[key] = r['estimate'] <= limits[key] and (not is_holdout or within)
    adequate = all(checks[k] for k in ('Q', 'F', 'H')) and not any(r['failures'] for r in overall.values())
    def a_dominates(other):
        a, x = overall['A'], overall[other]
        return a['Q'] is not None and x['Q'] is not None and (
            a['Q'] <= x['Q'] and a['T'] <= x['T'] and (a['Q'] < x['Q'] or a['T'] < x['T']))
    repair_rows = [r for r in table if r['arm'] == 'C']
    by_dist = {}
    for dist in base.DIST:
        keep = [case['dist'] == dist for case in cases]
        by_dist[dist] = {'delta_Q': float((c['Q']-b['Q'])[keep].mean()) if metrics['Q'] else None,
                         'R_BC': float(b['T'][keep].mean()/c['T'][keep].mean())}
    invalid = Counter()
    for path in (OUT / split / 'attempts').glob('*.json'):
        reason = read(path)['row']['reason']
        if reason is not None:
            invalid[reason] += 1
    return {'stage': split, 'maps': len(cases), 'blocks': len(blocks), 'measurements': len(table),
            'api_calls': 0, 'overall': overall, 'metrics': metrics, 'R_CB': reverse, 'checks': checks,
            'quality_value': adequate, 'pair_tradeoff': adequate and checks['R_BC'],
            'A_dominates': {arm: a_dominates(arm) for arm in ('B', 'C')}, 'by_distribution': by_dist,
            'paired_hits': {k: hits[k] for k in ('both', 'B_only', 'C_only', 'neither')},
            'invalid_attempts': dict(invalid),
            'repair': {k: sum(r[k] for r in repair_rows) for k in
                       ('repair_triggers', 'repair_pairs', 'repair_accepts', 'repair_published', 'repair_seconds')},
            'C_hits_from_repair': sum(r['hit_source'] == 'repair' for r in repair_rows)}


def report(dev, confirmed, decision, elapsed):
    latest = confirmed or dev
    m = latest['metrics']
    lines = ['# TSP400 近邻构造与 2-opt 路线改进', '',
             f'开发集 {dev["maps"]} 张地图，{dev["measurements"]} 次计时。'
             + (f'独立确认集 {confirmed["maps"]} 张地图，{confirmed["measurements"]} 次计时。'
                if confirmed else '封存的 32 张确认地图未计时。'),
             f'累计约 {elapsed/60:.1f} 分钟，API 调用 0 次。', '',
             '下表采用' + ('独立确认数据。' if confirmed else '开发集数据。'), '',
             '| 组 | 2 秒 gap | 达标秒数 | 5.09 秒 gap | 命中数 |',
             '|---|---:|---:|---:|---:|']
    for arm, row in latest['overall'].items():
        q, t, f = (f'{row[k]:.4f}' if row[k] is not None else '缺失' for k in ('Q', 'T', 'F'))
        lines.append(f'| {arm} | {q} | {t} | {f} | {row["hits"]}/{latest["blocks"]} |')
    lines += ['', '## 质量收益与速度取舍', '',
              '| 指标 | 点估计 | 双侧 95% 区间 | 单侧 98.75% 界限 | 条件通过 |',
              '|---|---:|---:|---:|---|']
    for name, row in m.items():
        if row is None:
            lines.append(f'| {name} | 缺失 | 缺失 | 缺失 | 否 |')
            continue
        scale = 100 if name == 'H' else 1
        lo, hi = (x*scale for x in row['ci95'])
        bound = row['adjusted_lower' if name == 'H' else 'adjusted_upper']*scale
        lines.append(f'| {name} | {row["estimate"]*scale:.4f} | [{lo:.4f}, {hi:.4f}] | {bound:.4f} |'
                     f' {"是" if latest["checks"][name] else "否"} |')
    lines += ['', 'Q、F、H 为 C 减 B 的百分点差。R_BC 为平均达标时间 B/C。',
              '开发集按点估计判定，校正界限用于独立确认。', '',
              '## 花费与覆盖情况', '']
    costs = latest['repair']
    n = latest['blocks']
    b, c = [latest['overall'][arm] for arm in ('B', 'C')]
    hits = latest['paired_hits']
    lines += [f'C 平均每次运行触发 {costs["repair_triggers"]/n:.2f} 次修路，'
              f'修路耗时 {1000*costs["repair_seconds"]/n:.2f} 毫秒。'
              f'每次运行平均有 {costs["repair_published"]/n:.2f} 条修过的路线在截止前改善了可交付答案。',
              f'B 在 2 秒内平均完成 {b["mean_iterations_2s"]:.2f} 次构造，C 完成 {c["mean_iterations_2s"]:.2f} 次。'
              f'C 首次达标来自修后路线的记录有 {latest["C_hits_from_repair"]} 条。',
              f'双方命中 {hits["both"]} 对，仅 B 命中 {hits["B_only"]} 对，仅 C 命中 {hits["C_only"]} 对，'
              f'双方未命中 {hits["neither"]} 对。', '', '## 决策', '', decision]
    tmp = OUT / '结论.tmp'
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    tmp.replace(OUT / '结论.md')


def collect(split, archive, models, solve, aco, plan):
    path = OUT / split
    prior.folders(path)
    blocks = []
    total = SIZES[split]*4
    for case in plan['maps'][split]:
        for block in case['blocks']:
            row = measure(path, case, block, archive, models, solve, aco, plan)
            blocks.append(row)
            count = len(blocks)
            write(OUT / 'state.json', {'status': 'running', 'stage': split, 'blocks': count, 'total': total,
                                       'api_calls': 0})
            if count == 1 or count % 8 == 0:
                print(f'{split}: {count}/{total} paired blocks', flush=True)
    assert sum(1 for _ in (path / 'raw').glob('*.json')) == total
    summary = summarize(split, blocks, plan)
    write(path / 'summary.json', summary)
    return summary


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No protocol to resume')
    plan = prepare()
    state_path = OUT / 'state.json'
    if state_path.exists() and read(state_path)['status'] == 'completed':
        print('Experiment already completed; results intact.', flush=True)
        return
    started = time.perf_counter()
    previous_elapsed = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    previous = base.previous
    previous.engine.source = previous.source
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            acceptance(archive, models, solve, aco, plan)
            dev = collect('development', archive, models, solve, aco, plan)
            go = dev['quality_value'] and not dev['A_dominates']['C']
            record = {'promoted': go, 'development_tradeoff': dev['pair_tradeoff'],
                      'protocol_sha256': sha(PLAN), 'development_sha256': sha(OUT / 'development/summary.json'),
                      'candidate_sha256': sha(__file__), 'A_dominates_C': dev['A_dominates']['C'],
                      'development_checks': dev['checks']}
            freeze = OUT / 'development_decision.json'
            if freeze.exists():
                assert read(freeze) == record
            else:
                write(freeze, record)
            confirmed = collect('confirmation', archive, models, solve, aco, plan) if go else None
        track = bool(confirmed and record['development_tradeoff'] and confirmed['pair_tradeoff'])
        frontier = track and not any(confirmed['A_dominates'].values())
        if not go:
            failures = '、'.join(k for k in ('Q', 'F', 'H') if not dev['checks'][k])
            reason = f'预设质量条件未通过（{failures}）' if failures else (
                'A 在 Q 和 T 的点估计上支配 C' if dev['A_dominates']['C'] else '出现计分缺失或算法失败')
            decision = f'开发集停止。{reason}。未获得独立确认的质量收益，保留 B 作为参照。'
        elif frontier:
            decision = 'B/C 的质量与速度取舍通过两阶段检验，A 未在点估计上支配两者。可以另立搜索器公平对照协议。'
        elif track:
            decision = 'B/C 之间的取舍通过，但 A 在点估计上支配其中至少一个成员。结论限于 B/C 配对。'
        elif confirmed['quality_value'] and confirmed['R_CB']['ci95'][1] < 1:
            decision = 'C 的固定时间质量收益通过确认，达标速度也有正向信号。可登记为强参照候选。'
        elif confirmed['quality_value']:
            note = '确认集出现的取舍属于探索性结果。' if confirmed['pair_tradeoff'] else '预设取舍条件未同时通过。'
            decision = f'C 的固定时间质量收益通过确认。{note}'
        else:
            reasons = '、'.join(k for k in ('Q', 'F', 'H') if not confirmed['checks'][k]) or '算法失败'
            decision = f'C 的质量收益未通过独立确认，原因涉及 {reasons}。'
        elapsed = previous_elapsed+time.perf_counter()-started
        write(OUT / 'summary.json', {'api_calls': 0, 'development': dev, 'confirmation': confirmed,
                                     'replicated_pair_tradeoff': track, 'tradeoff_with_A_reference': frontier,
                                     'decision': decision, 'session_seconds': elapsed})
        report(dev, confirmed, decision, elapsed)
        write(state_path, {'status': 'completed', 'stage': 'confirmation' if go else 'development',
                           'development_blocks': dev['blocks'],
                           'confirmation_blocks': confirmed['blocks'] if confirmed else 0, 'api_calls': 0})
    except InterruptedError as exc:
        progress = read(state_path) if state_path.exists() else {}
        write(state_path, {**progress, 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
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
            run(args.resume)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
