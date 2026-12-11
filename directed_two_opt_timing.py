"""Paired TSP400 timing of the frozen directed 2-opt rule."""

import argparse
from collections import Counter
import csv
import math
import msvcrt
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import near_neighbor_two_opt as prior
import numpy as np
import torch
import two_opt_opportunity as diagnostic

base, runner = prior.base, prior.runner
read, write, sha = prior.read, prior.write, prior.sha
save_block, load_block = prior.save_block, prior.load_block
CAP, CUTS, DATA = prior.CAP, prior.CUTS, prior.DATA
OUT = prior.OUT.parent / '20261203_定向2opt两秒等预算复验'
PLAN = OUT / 'protocol.json'
DESIGN = Path(__file__).with_name('实验流程设计_定向2opt两秒等预算复验_20261203.txt')
C = 'C_directed'
ARMS = ('A', 'B', C)


def freeze():
    old = read(prior.PLAN)
    base.timing.verify(old)
    archived = read(diagnostic.OUT / 'protocol.json')
    assert archived['source_protocol_sha256'] == sha(prior.PLAN)
    assert archived['analysis_sha256'] == sha(Path(diagnostic.__file__))
    assert (archived['anchors'], archived['neighbors'], archived['pairs_budget']) == (64, 12, 256)
    assert not (prior.OUT / 'confirmation').exists()
    assert read(prior.OUT / 'state.json')['confirmation_blocks'] == 0
    inputs = [prior.PLAN, DATA, DESIGN, Path(__file__), Path(diagnostic.__file__),
              diagnostic.OUT / 'protocol.json', diagnostic.OUT / 'summary.json',
              diagnostic.OUT / 'per_route.csv']
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in inputs}},
            'source_protocol_sha256': sha(prior.PLAN), 'arms': {**old['arms']},
            'anchors': 64, 'directed_neighbors': 12, 'api_calls': 0,
            'torch_threads': 1, 'python': sys.version, 'python_executable': sys.executable,
            'numpy': np.__version__, 'torch': str(torch.__version__)}
    del plan['arms']['C']
    plan['arms'][C] = 'B with the frozen directed output-only 2-opt rule'
    if PLAN.exists():
        assert read(PLAN) == plan, 'Frozen protocol or inputs changed'
    else:
        write(PLAN, plan)
    return plan


def neighbor_table(matrix, count):
    ranked = matrix.copy()
    np.fill_diagonal(ranked, np.inf)
    return np.argsort(ranked, axis=1, kind='stable')[:, :count].copy()


def best_pair(matrix, route, nearest, count):
    pairs = diagnostic.directed_pairs(matrix, route, nearest, count)
    deltas = prior.changes(matrix, route, pairs)
    index = int(np.argmin(deltas))
    return pairs, pairs[index], float(deltas[index])


def attempt_repair(matrix, route, nearest, native_cost, plan):
    started = time.perf_counter()
    count = plan['pairs_per_repair']
    pairs, (i, j), delta = best_pair(matrix, route, nearest, count)
    examined_at = time.perf_counter()
    info = {'evaluated': len(pairs), 'accepted': False, 'pair': [i, j],
            'predicted_delta': delta, 'selection_seconds': examined_at-started}
    improvement = None
    if delta < 0:
        candidate = route.copy()
        candidate[i+1:j+1] = route[i+1:j+1][::-1]
        assert np.array_equal(np.sort(candidate), np.arange(len(route)))
        exact = prior.closed_length(matrix, candidate)
        gain = prior.closed_length(matrix, route)-exact
        path = torch.from_numpy(candidate)[None, :]
        cost = float(torch.from_numpy(matrix)[path, torch.roll(path, 1, dims=1)].sum(dim=1)[0])
        info.update(improved_length=gain, repaired_length64=exact, native_improvement=native_cost-cost)
        if gain > plan['accept_epsilon'] and cost < native_cost:
            info['accepted'] = True
            improvement = cost, candidate.tolist()
    info['swap_seconds'] = time.perf_counter()-examined_at
    return info, improvement


def trajectory(points, seed, score, aco, arm, ref, plan, fixed=None):
    runner.seed_all(seed)
    started = time.perf_counter()
    distances = runner.distances(points)
    ds32 = distances.astype(np.float32)
    heuristic = base.build_heuristic(distances, score, 'A' if arm == 'A' else 'B', plan)
    solver = aco(ds32, heuristic, n_ants=plan['ants'])
    nearest, prep_seconds = None, 0.
    if arm == C:
        before = time.perf_counter()
        nearest = neighbor_table(ds32, plan['directed_neighbors'])
        prep_seconds = time.perf_counter()-before
    trace, events, repairs, routes = [], [], [], {}
    raw_best = published = math.inf
    elapsed = time.perf_counter()-started
    error = None
    while (len(trace) < fixed if fixed is not None else elapsed < CAP):
        ordinal = len(trace)+1
        cost = float(solver.run(1))
        if not math.isfinite(cost) or cost <= 0:
            error = {'reason': 'invalid_aco_objective', 'iteration': ordinal, 'objective': repr(cost)}
            break
        new = cost < raw_best
        if new:
            raw_best = cost
            raw_name = f'{ordinal}:raw'
            routes[raw_name] = solver.shortest_path.tolist()
        elapsed = time.perf_counter()-started
        trace.append({'iteration': ordinal, 'objective': cost, 'route_key': raw_name, 'seconds': elapsed})
        if cost < published:
            events.append({**trace[-1], 'source': 'raw'})
            published = cost
        if fixed is None and elapsed >= CAP:
            break
        if arm == C and new:
            repair_started = time.perf_counter()
            try:
                info, improved = attempt_repair(ds32, np.asarray(routes[raw_name]), nearest, cost, plan)
            except RuntimeError as exc:
                if not str(exc).startswith('Directed screening supplied only '):
                    raise
                error = {'reason': str(exc), 'iteration': ordinal, 'route_key': raw_name}
                break
            contribution = improved is not None and improved[0] < published
            if improved is not None:
                repaired_name = f'{ordinal}:repair'
                routes[repaired_name] = improved[1]
            elapsed = time.perf_counter()-started
            repairs.append({**info, 'iteration': ordinal, 'seconds': elapsed,
                            'duration': elapsed-(repair_started-started), 'published': contribution})
            if contribution:
                published = improved[0]
                events.append({'iteration': ordinal, 'objective': published, 'route_key': repaired_name,
                               'seconds': elapsed, 'source': 'repair'})
        if fixed is not None:
            trace[-1]['pheromone_sha256'] = base.hashlib.sha256(solver.pheromone.numpy().tobytes()).hexdigest()
    elapsed = time.perf_counter()-started
    for event in events:
        base.audit_route(routes[event['route_key']], event['objective'], ds32)
    return {'trace': trace, 'events': events, 'repairs': repairs, 'routes': routes, 'seconds': elapsed,
            'neighbor_table_seconds': prep_seconds, 'algorithm_error': error,
            **prior.score_events(events, trace, ref)}


def identity(case, seed, protocol_sha):
    return {'map': case['id'], 'dist': case['dist'], 'seed': seed,
            'coordinate_sha256': case['coordinate_sha256'], 'protocol_sha256': protocol_sha}


def block_path(case, seed):
    return f"{case['id']}_{seed}.json"


def paused():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def measure(folder, case, block, archive, models, solve, aco, plan, inject_pause=False):
    points = archive[case['id']]
    assert base.fingerprint(points) == case['coordinate_sha256']
    seed = block['seed']
    order = [C if arm == 'C' else arm for arm in block['order']]
    name = block_path(case, seed)
    tag = identity(case, seed, sha(PLAN))
    path = folder / 'references' / name
    if path.exists():
        ref = load_block(path, tag)
    else:
        if reason := paused():
            raise InterruptedError(reason)
        if folder.name == 'development':
            old = prior.OUT / 'development' / 'references' / name
            archived = load_block(old, identity(case, seed, plan['source_protocol_sha256']))
            ref = {**archived, 'identity': tag, 'archived_reference_sha256': sha(old)}
        else:
            b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
            goal = solve(points, seed+plan['target_seed_offset'], models['SO_05'], aco,
                         max_iterations=plan['target_iterations'])
            ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'],
                   'target': goal['trace'][-1]['objective']}
        assert all(math.isfinite(ref[key]) and ref[key] > 0 for key in ('baseline', 'target'))
        save_block(path, ref)
    tag = {**tag, 'reference_sha256': sha(path)}
    final = folder / 'raw' / name
    if final.exists():
        result = load_block(final, tag)
        assert result['order'] == order and set(result['records']) == set(ARMS) and result['reason'] is None
        return result
    for attempt in range(plan['attempt_limit']):
        if reason := paused():
            raise InterruptedError(reason)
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
            if reason := paused():
                row['reason'] = reason
                break
            first = base.monitor.ticks()
            result = trajectory(points, seed, models[base.REFERENCE], aco, arm, ref, plan)
            last = base.monitor.ticks()
            busy = 1-(last[0]-first[0])/max(1, last[1]-first[1])
            row['records'][arm] = {**result, 'cpu_busy': busy}
            reason = paused()
            if reason or busy > plan['cpu_limit'] or inject_pause:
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


def replay(archive, plan):
    with (diagnostic.OUT / 'per_route.csv').open(encoding='utf-8-sig', newline='') as file:
        expected = {(row['map'], int(row['seed']), int(row['iteration'])): float(row['directed_pp'])
                    for row in csv.DictReader(file)}
    windows, checks, accepts = [], 0, 0
    for case in plan['maps']['development']:
        matrix = runner.distances(archive[case['id']]).astype(np.float32)
        nearest = neighbor_table(matrix, plan['directed_neighbors'])
        stable = np.argsort(np.where(np.eye(len(matrix), dtype=bool), np.inf, matrix),
                            axis=1, kind='stable')[:, :diagnostic.NEIGHBORS]
        assert np.array_equal(nearest, stable)
        for block in case['blocks']:
            seed = block['seed']
            path = prior.OUT / 'development'
            tag = identity(case, seed, plan['source_protocol_sha256'])
            name = block_path(case, seed)
            ref = path / 'references' / name
            saved = prior.checked_pair(load_block(path / 'raw' / name, {**tag, 'reference_sha256': sha(ref)}),
                                       block['order'])
            b, denominator = saved['records']['B'], saved['reference']['baseline']
            costs, gains = [], []
            for event in b['events']:
                if event['seconds'] > CUTS['2s']:
                    break
                route = np.asarray(b['routes'][event['route_key']])
                count = plan['pairs_per_repair']
                pairs, pair, delta = best_pair(matrix, route, nearest, count)
                expected_pairs = diagnostic.directed_pairs(matrix, route, stable, count)
                assert pairs == expected_pairs and len(set(pairs)) == count
                predicted = prior.changes(matrix, route, expected_pairs)
                index = int(np.argmin(predicted))
                assert pair == expected_pairs[index] and delta == predicted[index]
                info, improved = attempt_repair(matrix, route, nearest, event['objective'], plan)
                assert info['pair'] == list(pair) and info['predicted_delta'] == delta
                accepts += int(improved is not None)
                gain = -delta if delta < -plan['accept_epsilon'] else 0.
                expected_gain = expected.pop((case['id'], seed, event['iteration']))
                assert abs(gain*100/denominator-expected_gain) < 1e-10
                costs.append(prior.closed_length(matrix, route))
                gains.append(gain)
                checks += 1
            windows.append(max(0., costs[-1]-min(cost-gain for cost, gain in zip(costs, gains)))*100/denominator)
    mean = float(np.mean(windows))
    assert not expected and checks == 616 and len(windows) == 64 and round(mean, 4) == .2697
    return {'routes': checks, 'accepted_at_native_precision': accepts, 'window_improvement_pp': mean}


def validate(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    prior.prior.folders(folder)
    verified = folder / 'verified.json'
    if verified.exists():
        assert read(verified)['protocol_sha256'] == sha(PLAN)
        return
    case = plan['maps']['repair_smoke'][0]
    first, second = case['blocks'][:2]
    evidence = folder / 'rule_checks.json'
    if not evidence.exists():
        checks = replay(archive, plan)
        point = archive[case['id']]
        ref = {'target': 0, 'baseline': 1}
        args = (point, first['seed'], models[base.REFERENCE], aco)
        b, c = [trajectory(*args, arm, ref, plan, fixed=48) for arm in ('B', C)]
        for reference, candidate in zip(b['trace'], c['trace'], strict=True):
            for key in ('objective', 'pheromone_sha256', 'route_key'):
                assert reference[key] == candidate[key]
            assert b['routes'][reference['route_key']] == c['routes'][candidate['route_key']]
        assert not b['algorithm_error'] and not c['algorithm_error']
        assert len(b['trace']) == 48 and [x['iteration'] for x in c['repairs']] == [
            x['iteration'] for x in b['events']]
        for step in b['trace']:
            assert step['objective'] >= min(e['objective'] for e in c['events']
                                            if e['iteration'] <= step['iteration'])
        events = [{'seconds': 1.9, 'objective': 12, 'source': 'raw'},
                  {'seconds': 2.1, 'objective': 9, 'source': 'repair'},
                  {'seconds': CAP+.01, 'objective': 7, 'source': 'repair'}]
        for target, hit, sec in ((13, True, 1.9), (10, True, 2.1), (8, False, CAP)):
            score = prior.score_events(events, [], {'target': target, 'baseline': 20})
            assert (score['hit'], score['hit_seconds']) == (hit, sec)
            assert score['snapshots']['2s'] == events[0] and score['snapshots']['5.09s'] == events[1]
        write(evidence, {**checks, 'fixed_iterations': 48, 'raw_and_pheromone_match': True,
                         'event_cutoffs_verified': True})
        print(f"Replay complete: {checks['routes']} routes, {checks['window_improvement_pp']:.6f} pp", flush=True)
    measure(folder, case, first, archive, models, solve, aco, plan)
    first_final = folder / 'raw' / block_path(case, first['seed'])
    marker = folder / 'paused.json'
    if not marker.exists():
        try:
            measure(folder, case, second, archive, models, solve, aco, plan, inject_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(first_final)})
            raise
        raise AssertionError('Expected acceptance pause')
    resumed = measure(folder, case, second, archive, models, solve, aco, plan)
    pauses = [row for p in (folder / 'attempts').glob('*.json')
              if (row := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(pauses) == len(pauses[0]['records']) == 1
    assert resumed['attempt'] > pauses[0]['attempt'] and resumed['order'] == pauses[0]['order']
    assert read(marker)['first_sha256'] == sha(first_final)
    write(verified, {'protocol_sha256': sha(PLAN), 'rules_sha256': sha(evidence),
                     'completed_block_sha256': sha(first_final), 'replacement_attempt': resumed['attempt']})


def row_metrics(block, arm):
    rec = block['records'][arm]
    ref = block['reference']
    score = prior.score_events(rec['events'], rec['trace'], ref)
    assert all(rec[key] == value for key, value in score.items())
    last = next((step for step in reversed(rec['trace']) if step['seconds'] <= CUTS['2s']), None)
    hit = rec['hit_event'] or {}
    repairs = rec['repairs']
    return {**{k: block['identity'][k] for k in ('map', 'dist', 'seed')},
            'arm': arm, 'position': block['order'].index(arm)+1, 'baseline': ref['baseline'], 'target': ref['target'],
            'Q': rec['gap']['2s'], 'Q3_5': rec['gap']['3.5s'], 'F': rec['gap']['5.09s'],
            'raw_Q': runner.gap(last['objective'], ref['baseline']) if last else None,
            'T': rec['hit_seconds'], 'H': int(rec['hit']), 'hit_source': hit.get('source'),
            'failure': rec['failure'] or rec['algorithm_error'] is not None,
            'error': (rec['algorithm_error'] or {}).get('reason'), 'cpu_busy': rec['cpu_busy'],
            **{f'iterations_{k}': v for k, v in rec['iterations_at'].items()},
            'repair_triggers': len(repairs), 'evaluated_pairs': sum(r['evaluated'] for r in repairs),
            'accepted_repairs': sum(r['accepted'] for r in repairs),
            'published_repairs': sum(r['published'] and r['seconds'] <= CAP for r in repairs),
            'prep_seconds': rec['neighbor_table_seconds'], 'repair_seconds': sum(r['duration'] for r in repairs),
            'selection_seconds': sum(r['selection_seconds'] for r in repairs),
            'swap_seconds': sum(r['swap_seconds'] for r in repairs)}


CORE = ('Q', 'Q3_5', 'F', 'H', 'T', 'raw_Q', 'iterations_2s', 'iterations_3.5s', 'iterations_5.09s')
COSTS = ('prep_seconds', 'repair_seconds', 'repair_triggers', 'evaluated_pairs', 'accepted_repairs',
         'published_repairs', 'selection_seconds', 'swap_seconds')


def describe(blocks, cases, folder, plan):
    rows = [row_metrics(block, arm) for block in blocks for arm in ARMS]
    assert all(row['cpu_busy'] <= plan['cpu_limit'] for row in rows)
    keys = {(row['map'], row['seed'], row['arm']): row for row in rows}
    assert len(keys) == len(blocks)*3
    maps = []
    for case in cases:
        for arm in ARMS:
            group = [keys[(case['id'], block['seed'], arm)] for block in case['blocks']]
            maps.append({'map': case['id'], 'dist': case['dist'], 'arm': arm,
                         **{k: float(np.mean([r[k] for r in group])) if all(r[k] is not None for r in group) else None
                            for k in (*CORE, *COSTS)},
                         'failures': sum(r['failure'] for r in group)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', maps)
    vectors = {arm: {k: np.array([row[k] for row in maps if row['arm'] == arm], dtype=float)
                     for k in (*CORE, *COSTS)} for arm in ARMS}
    def mean(v):
        return float(v.mean()) if np.isfinite(v).all() else None
    overall = {arm: {**{k: mean(v) for k, v in vectors[arm].items()},
                     'hits': sum(r['H'] for r in rows if r['arm'] == arm),
                     'failures': sum(r['failure'] for r in rows if r['arm'] == arm)}
               for arm in ARMS}
    b, c = vectors['B'], vectors[C]
    draws = base.bootstrap(cases, plan)
    metrics = {k: runner.stats(c[k]-b[k], draws, tail=plan['tail']) for k in ('Q', 'F', 'H')}
    metrics['R_BC'] = runner.stats(b['T'], draws, c['T'], tail=plan['tail'])
    metrics['R_CB'] = runner.stats(c['T'], draws, b['T'])
    decomposition = {'net_improvement_pp': b['Q']-c['Q'], 'construction_difference_pp': b['Q']-c['raw_Q'],
                     'direct_repair_gain_pp': c['raw_Q']-c['Q']}
    assert np.allclose(decomposition['net_improvement_pp'], decomposition['construction_difference_pp'] +
                       decomposition['direct_repair_gain_pp'], equal_nan=True, atol=1e-10)
    holdout = folder.name == 'confirmation'
    limits = plan['thresholds']
    checks = {}
    for k in ('Q', 'F', 'H', 'R_BC'):
        metric = metrics[k]
        if metric is None:
            checks[k] = False
        elif k == 'H':
            checks[k] = metric['estimate'] >= limits[k] and (not holdout or metric['adjusted_lower'] >= limits[k])
        else:
            bound = metric['adjusted_upper']
            confirm = bound <= limits['F'] if k == 'F' else bound < (0 if k == 'Q' else 1)
            checks[k] = metric['estimate'] <= limits[k] and (not holdout or confirm)
    a = overall['A']
    def a_dominates(x):
        return a['Q'] is not None and x['Q'] is not None and a['Q'] <= x['Q'] and a['T'] <= x['T'] and (
            a['Q'] < x['Q'] or a['T'] < x['T'])
    quality = all(checks[k] for k in ('Q', 'F', 'H')) and not any(x['failures'] for x in overall.values())
    hits = Counter((block['records']['B']['hit'], block['records'][C]['hit']) for block in blocks)
    dist = {}
    for name in base.DIST:
        take = [case['dist'] == name for case in cases]
        dist[name] = {**{k: mean(v[take]) for k, v in decomposition.items()},
                      'R_BC': mean(b['T'][take])/mean(c['T'][take]),
                      'iteration_difference_2s': mean((c['iterations_2s']-b['iterations_2s'])[take])}
    invalid = Counter(reason for path in (folder / 'attempts').glob('*.json')
                      if (reason := read(path)['row']['reason']) is not None)
    return {'stage': folder.name, 'maps': len(cases), 'blocks': len(blocks), 'measurements': len(rows),
            'api_calls': 0, 'overall': overall, 'metrics': metrics, 'checks': checks, 'quality_value': quality,
            'speed_quality_tradeoff': quality and checks['R_BC'],
            'A_dominates': {arm: a_dominates(overall[arm]) for arm in ('B', C)},
            'decomposition': {k: runner.stats(v, draws) for k, v in decomposition.items()},
            'paired_hits': {name: hits[tup] for name, tup in
                            zip(('both', 'B_only', 'C_only', 'neither'), ((1, 1), (1, 0), (0, 1), (0, 0)))},
            'first_hit_from_repair': sum(r['arm'] == C and r['hit_source'] == 'repair' for r in rows),
            'by_distribution': dist, 'invalid_attempts': dict(invalid)}


def collect(stage, archive, models, solve, aco, plan):
    path = OUT / stage
    cases = plan['maps'][stage]
    total = 4*len(cases)
    prior.prior.folders(path)
    results = []
    for case in cases:
        for block in case['blocks']:
            results.append(measure(path, case, block, archive, models, solve, aco, plan))
            count = len(results)
            write(OUT / 'state.json', {'status': 'running', 'stage': stage, 'blocks': count, 'total': total,
                                       'api_calls': 0})
            if count == 1 or count % 8 == 0:
                print(f'{stage}: {count}/{total} paired blocks', flush=True)
    assert len(list((path / 'raw').glob('*.json'))) == total
    summary = describe(results, cases, path, plan)
    write(path / 'summary.json', summary)
    return summary


def final_decision(dev, confirm, promoted):
    tradeoff = bool(confirm and dev['speed_quality_tradeoff'] and confirm['speed_quality_tradeoff'])
    supported_against_a = tradeoff and not any(confirm['A_dominates'].values())
    if not promoted:
        failed = '、'.join(k for k in ('Q', 'F', 'H') if not dev['checks'][k])
        why = f'判定项未达标（{failed}）' if failed else (
            'A 在质量和达标时间上的点估计支配改进版 C' if dev['A_dominates'][C] else '出现算法或计分失败')
        decision = f'开发停止。{why}。'
    elif supported_against_a:
        decision = '质量收益和 B 的达标速度优势均通过两阶段检验。A 的点估计未支配任何一端。'
    elif tradeoff:
        decision = 'B 和改进版 C 的取舍在两阶段成立。A 的点估计支配至少一端，结论限于两组对照。'
    elif confirm['quality_value']:
        decision = '改进版 C 通过固定时间质量确认，可登记为质量参照候选。'
        if confirm['speed_quality_tradeoff']:
            decision += '确认集的 B 速度优势列为探索性观察。'
        elif confirm['metrics']['R_CB']['ci95'][1] < 1:
            decision += '改进版 C 的达标时间也呈正向信号。'
    else:
        failed = '、'.join(k for k in ('Q', 'F', 'H') if not confirm['checks'][k]) or '算法或计分失败'
        decision = f'独立确认未通过。涉及 {failed}。'
    return {'decision': decision, 'replicated_pair_tradeoff': tradeoff,
            'tradeoff_with_A_reference': supported_against_a}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = freeze()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Experiment already completed.', flush=True)
        return 0
    started = time.perf_counter()
    elapsed = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    previous = base.previous
    previous.engine.source = previous.source
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            validate(archive, models, solve, aco, plan)
            dev = collect('development', archive, models, solve, aco, plan)
            go = dev['quality_value'] and not dev['A_dominates'][C]
            freeze_path = OUT / 'development_decision.json'
            record = {'promoted': go, 'development_tradeoff': dev['speed_quality_tradeoff'],
                      'protocol_sha256': sha(PLAN), 'development_summary_sha256': sha(OUT / 'development/summary.json'),
                      'candidate_sha256': sha(Path(__file__)), 'checks': dev['checks'],
                      'A_dominates_C_directed': dev['A_dominates'][C]}
            if freeze_path.exists():
                assert read(freeze_path) == record
            else:
                write(freeze_path, record)
            print(f'Development promotion: {go}', flush=True)
            confirm = collect('confirmation', archive, models, solve, aco, plan) if go else None
        decision = final_decision(dev, confirm, go)
        write(OUT / 'summary.json', {'api_calls': 0, 'development': dev, 'confirmation': confirm,
                                     **decision, 'session_seconds': elapsed+time.perf_counter()-started})
        write(status, {'status': 'completed', 'stage': 'confirmation' if go else 'development',
                       'development_blocks': dev['blocks'], 'confirmation_blocks': confirm['blocks'] if confirm else 0,
                       'api_calls': 0})
        print('Formal timing complete.', flush=True)
        return 0
    except InterruptedError as exc:
        progress = read(status) if status.exists() else {'stage': 'acceptance'}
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
