"""Frozen zero-API TSP400 structure diagnostic with resumable paired blocks."""

import argparse
import csv
import hashlib
import itertools
import msvcrt
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import objective_comparison_search as previous
from run_stage3d import coords
import torch

OUT = HERE.parent / '实验数据存放（标记时间内容）' / '20261202_结构互补验证'
DATA = OUT / 'cases.npz'
HISTORY = HERE / 'runs/objective_comparison_holdout01'
DESIGN = HERE / '实验流程设计_结构互补与双目标搜索_20261202.txt'
read, write, sha = previous.read, previous.write, previous.sha
timing = previous.search.old.timing
monitor = previous.search.MONITOR
REFERENCE = 'TUNE_4_10'
REFS = (REFERENCE, 'TUNE_1_11', 'TUNE_3_09', 'C3_MEOH_15')
PROBES = {'B': ('B',), 'A_to_B': ('A', 'B'), 'B_to_A': ('B', 'A')}
DIST = tuple(timing.old.DISTS)
CUTS = {'2s': 2., '3.5s': 3.5, '5.09s': 5.090523776002229}
CAP = CUTS['5.09s']
STATISTICS = ('Q', 'T', 'F', 'H')


def fingerprint(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype='<f8').tobytes()).hexdigest()


def prepare():
    path = OUT / 'protocol.json'
    if path.exists():
        plan = read(path)
        timing.verify(plan)
        return plan
    historical = read(HISTORY / 'protocol.json')
    timing.verify(historical)
    assert historical['references'] == list(REFS) and historical['budgets'] == CUTS
    assert historical['quality_targets'] == [60]
    histories = [HISTORY / 'raw' / (block['id'] + '.json')
                 for case in historical['instances'] for block in case['blocks']]
    assert len(histories) == len(set(histories)) == 48
    cases = timing.datasets(DATA, {'smoke': 1, 'development': 3, 'confirmation': 6}, 7226120200)
    with np.load(DATA) as archive:
        fingerprints = {name: fingerprint(archive[name]) for name in archive.files}
    assert len(fingerprints) == len(set(fingerprints.values())) == 40
    known = set(fingerprints.values())
    checked = []
    for path_old in sorted((HERE / 'runs').rglob('*.npz')):
        with np.load(path_old, allow_pickle=False) as old:
            for key in old.files:
                try:
                    array = old[key]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    for points in array.reshape(-1, 400, 2):
                        assert fingerprint(points) not in known, path_old
        checked.append(str(path_old))
    for index, case in enumerate(itertools.chain.from_iterable(cases.values())):
        case['coordinate_seed'] = case.pop('seed') + 3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
        case['solver_seeds'] = [1726120200 + index * 17 + j for j in range(2)]
    references = {cid: str(previous.source(cid)) for cid in (*REFS, 'B0', 'SO_05')}
    paths = [Path(__file__), DESIGN, DATA, Path(coords.__code__.co_filename),
             HISTORY / 'protocol.json', HISTORY / 'summary.json', *histories,
             *map(Path, references.values()), *map(Path, historical['files'])]
    plan = {
        'cases': cases, 'files': {str(p): sha(p) for p in paths},
        'checked_historical_archives': checked, 'historical_final_blocks': [str(p) for p in histories],
        'reference_sources': references, 'reference': REFERENCE, 'api_calls': 0,
        'probes': PROBES, 'neighbors': 12, 'far_multiplier': .5, 'switch_seconds': 1.,
        'deadlines': CUTS, 'baseline_iterations': 40, 'target_iterations': 60,
        'target_seed_offset': 91373, 'cpu_limit': .25, 'attempt_limit': 20,
        'bootstrap_draws': 10000, 'bootstrap_seed': 1726120299,
        'thresholds': {'quality_gain_pp': .25, 'speed_ratio': .90, 'quality_time_ratio': 1.10,
                       'gap_protection_pp': .25, 'hit_protection': -.05},
        'confirmation_tests': 'Four one-sided bounds per frozen role, plus two for the frozen directed pair if any. Point estimates must reach practical thresholds and each nominee must be nondominated by the four reference point estimates.',
        'role_order': ['quality', 'speed'], 'nomination_ties': list(PROBES),
        'pair_selection': 'Freeze at most one pair among nominees and references, including a nominee. Endpoints must be nondominated in that set on development means. Require practical crossovers. Prefer two nominees, then greatest Q gain, then lowest speed ratio, then IDs.',
    }
    write(path, plan)
    return plan


def read_history():
    historical = read(HISTORY / 'protocol.json')
    rows = []
    for case in historical['instances']:
        for block in case['blocks']:
            row = read(HISTORY / 'raw' / (block['id'] + '.json'))
            assert row['valid'] and row['case'] == block and all(cid in row['records'] for cid in REFS)
            rows.append(row)
    assert len(rows) == 48
    old = read(HISTORY / 'summary.json')['overall']
    for cid in REFS:
        for cap in CUTS:
            assert np.isclose(np.mean([r['records'][cid]['gap'][cap] for r in rows]), old[cid]['gap'][cap])
        target = [r['records'][cid]['targets']['60'] for r in rows]
        assert np.isclose(np.mean([r['seconds'] for r in target]), old[cid]['time_to_target'])
        assert np.isclose(np.mean([r['hit'] for r in target]), old[cid]['hit_rate'])
    return historical['instances'], rows


def bootstrap(cases, plan):
    rng = np.random.default_rng(plan['bootstrap_seed'])
    groups = [[i for i, c in enumerate(cases) if c['dist'] == dist] for dist in DIST]
    assert len({len(group) for group in groups}) == 1 and groups[0]
    return np.concatenate([rng.choice(g, (plan['bootstrap_draws'], len(g))) for g in groups], axis=1)


def history_analysis(plan):
    cases, rows = read_history()
    samples = bootstrap(cases, plan)
    summary, details = {}, []
    forms = {'primary': (REFERENCE, 'TUNE_1_11', 'C3_MEOH_15'), 'sensitivity': REFS}
    for form, ids in forms.items():
        summary[form] = {}
        for metric in ('Q', 'T'):
            def value(record):
                return record['gap']['2s'] if metric == 'Q' else record['targets']['60']['seconds']

            values = np.array([[value(row['records'][cid]) for cid in ids] for row in rows])
            values = values.reshape(len(cases), 2, len(ids))
            winners = values.argmin(axis=2)
            i = np.arange(len(cases))[:, None]
            j = np.arange(2)[None, :]
            base = values[:, :, 0].mean(axis=1)
            means = {'fixed': base, 'oracle': values[i, j, winners].mean(axis=1),
                     'cross_seed': values[i, j, winners[:, ::-1]].mean(axis=1)}
            effects = {}
            for kind, array in means.items():
                delta = array - base
                effects[kind] = {'mean': float(array.mean()), 'delta': float(delta.mean()),
                                 'ci95': np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist(),
                                 'by_distribution': {dist: float(np.mean(
                                     [d for d, c in zip(delta, cases) if c['dist'] == dist])) for dist in DIST}}
            summary[form][metric] = {
                **effects, 'winner_seed_blocks': {cid: int((winners == k).sum()) for k, cid in enumerate(ids)},
                'winner_maps_seed_mean': {cid: int((values.mean(axis=1).argmin(axis=1) == k).sum())
                                          for k, cid in enumerate(ids)},
                'same_winner_maps': int((winners[:, 0] == winners[:, 1]).sum())}
            for k, case in enumerate(cases):
                for seed in range(2):
                    details.append({'pool': form, 'metric': metric, 'instance': case['id'], 'dist': case['dist'],
                                    'evaluated_seed': case['solver_seeds'][seed], 'fixed': values[k, seed, 0],
                                    'oracle_member': ids[winners[k, seed]], 'oracle': values[k, seed, winners[k, seed]],
                                    'cross_seed_member': ids[winners[k, 1-seed]],
                                    'cross_seed': values[k, seed, winners[k, 1-seed]],
                                    **{cid: values[k, seed, a] for a, cid in enumerate(ids)}})
    write(OUT / 'history_summary.json', summary)
    detail_path = OUT / 'history_per_instance.csv'
    temporary = detail_path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=[*list(details[0])[:-3], *REFS])
        writer.writeheader()
        writer.writerows(details)
    temporary.replace(detail_path)
    return summary


def build_heuristic(distances, score, rule, plan):
    h = np.asarray(score(distances.copy()), dtype=float)
    mask = ~np.eye(len(distances), dtype=bool)
    assert h.shape == distances.shape and np.isfinite(h).all() and (h[mask] > 0).all()
    if rule == 'B':
        ranked = distances.copy()
        np.fill_diagonal(ranked, np.inf)
        near = np.argsort(ranked, axis=1, kind='stable')[:, :plan['neighbors']]
        mask[np.arange(len(ranked))[:, None], near] = False
        h[mask] *= plan['far_multiplier']
    h = np.maximum(h, 1e-9)
    np.fill_diagonal(h, 1.)
    return torch.from_numpy(h.astype(np.float32))


def audit_route(route, objective, distances):
    path = np.asarray(route, dtype=int)
    assert np.array_equal(np.sort(path), np.arange(len(distances)))
    length = float(np.sum(distances[path, np.roll(path, -1)], dtype=np.float64))
    assert abs(length - objective) <= 2e-5 * max(1., length)


def trajectory(points, seed, score, rules, target, baseline, aco, plan, fixed=None, force_switch=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    start = time.perf_counter()
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(distances, 1.)
    float_distances = distances.astype(np.float32)
    solver = aco(float_distances, build_heuristic(distances, score, rules[0], plan), n_ants=12)
    trace, routes = [], {}
    best, switch, first_hit = float('inf'), None, None
    while True:
        index = len(trace) + 1
        if len(rules) == 2 and trace and switch is None:
            if force_switch or trace[-1]['seconds'] >= plan['switch_seconds']:
                switch_start = time.perf_counter() - start
                solver.heuristic = build_heuristic(distances, score, rules[1], plan)
                switch = {'started_seconds': switch_start, 'finished_seconds': time.perf_counter() - start,
                          'first_iteration': index, 'rule': rules[1]}
        cost = float(solver.run(1))
        assert np.isfinite(cost) and cost > 0
        if cost < best:
            routes[str(index)] = solver.shortest_path.tolist()
            best = cost
        elapsed = time.perf_counter() - start
        trace.append({'iteration': index, 'objective': cost, 'route_key': next(reversed(routes)),
                      'seconds': elapsed})
        if first_hit is None and elapsed <= CAP and cost <= target:
            first_hit = elapsed
        if index == fixed or (fixed is None and elapsed >= CAP):
            break
    snapshots = {key: next((r for r in reversed(trace) if r['seconds'] <= limit), None)
                 for key, limit in CUTS.items()}
    for snapshot in [v for v in snapshots.values() if v is not None] + [trace[-1]]:
        audit_route(routes[snapshot['route_key']], snapshot['objective'], float_distances)
    return {'trace': trace, 'routes': routes, 'snapshots': snapshots, 'switch': switch, 'seconds': elapsed,
            'gap': {key: 100 * (row['objective'] / baseline - 1) if row else None
                    for key, row in snapshots.items()},
            'time_to_target': first_hit if first_hit is not None else CAP, 'hit': first_hit is not None,
            'failure': snapshots['2s'] is None}


def smoke(plan, data, solve, aco, models):
    case = plan['cases']['smoke'][0]
    points, seed = data[case['id']], case['solver_seeds'][0]
    old = solve(points, seed, models[REFERENCE], aco, max_iterations=3)
    a = trajectory(points, seed, models[REFERENCE], ('A',), 0, 1, aco, plan, fixed=3)
    assert [r['objective'] for r in old['trace']] == [r['objective'] for r in a['trace']]
    assert old['routes'] == a['routes']
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(distances, 1.)
    h1 = build_heuristic(distances, models[REFERENCE], 'A', plan)
    h2 = build_heuristic(distances, models[REFERENCE], 'B', plan)
    mask = ~torch.eye(len(distances), dtype=torch.bool)
    probs = lambda h: torch.nn.functional.normalize(h * mask, p=1, dim=1)
    assert torch.any(torch.abs(probs(h1) - probs(h2)) > 1e-6) and torch.all(h2 > 0)
    checks = {}
    # Capture the matrices the unchanged sampler actually reads on iterations 1 and 2.
    class InspectACO(aco):
        def run(self, n_iterations):
            checks['matrices'].append(self.heuristic.clone())
            return super().run(n_iterations)

    results = {}
    for cid, first, second in [('A_to_B', h1, h2), ('B_to_A', h2, h1)]:
        checks['matrices'] = []
        row = trajectory(points, seed, models[REFERENCE], PROBES[cid], 0, 1, InspectACO, plan,
                         fixed=2, force_switch=True)
        assert row['switch']['first_iteration'] == 2
        assert torch.equal(checks['matrices'][0], first) and torch.equal(checks['matrices'][1], second)
        results[cid] = row['switch']
    write(OUT / 'smoke.json', {'case': case['id'], 'fixed_iterations_match': 3,
                               'changes_move_probabilities': True, 'switch_checks': results})


def check_stop():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if monitor.dd2_running():
        return 'DD2'
    return None


def collect(split, ids, plan, data, solve, aco, models, pause_once=False):
    stage = OUT / split
    for name in ('raw', 'attempts', 'references'):
        (stage / name).mkdir(exist_ok=True, parents=True)
    cases = plan['cases'][split]
    rows = []
    for case in cases:
        points = data[case['id']]
        assert fingerprint(points) == case['coordinate_sha256']
        for seed in case['solver_seeds']:
            stem = f"{case['id']}_{seed}"
            final = stage / 'raw' / f'{stem}.json'
            reference = stage / 'references' / f'{stem}.json'
            if final.exists():
                row = read(final)
                if (not row['valid'] or row['case'] != case['id'] or row['seed'] != seed
                        or set(row['records']) != set(ids) or row['coordinate_sha256'] != fingerprint(points)
                        or row['protocol_sha256'] != sha(OUT / 'protocol.json')
                        or row['reference_sha256'] != sha(reference)):
                    raise RuntimeError(f'Invalid saved block: {final}')
                rows.append(row)
                continue
            if check_stop():
                raise InterruptedError(check_stop())
            if not reference.exists():
                base = solve(points, seed, models['B0'], aco, max_iterations=40)
                target = solve(points, seed + 91373, models['SO_05'], aco, max_iterations=60)
                write(reference, {'baseline': base['fixed']['40']['objective'],
                                  'target': target['trace'][59]['objective']})
            ref = read(reference)
            for attempt in range(plan['attempt_limit']):
                path = stage / 'attempts' / f'{stem}_{attempt:02d}.json'
                if path.exists():
                    resume_row = read(path)
                    if resume_row['valid']:
                        assert resume_row['case'] == case['id'] and resume_row['seed'] == seed
                        assert set(resume_row['records']) == set(ids)
                        assert resume_row['protocol_sha256'] == sha(OUT / 'protocol.json')
                        assert resume_row['reference_sha256'] == sha(reference)
                        assert resume_row['coordinate_sha256'] == case['coordinate_sha256']
                        row = resume_row
                        break
                    continue
                order = list(ids)
                random.Random(seed + 17 * attempt).shuffle(order)
                row = {'case': case['id'], 'dist': case['dist'], 'seed': seed, 'order': order,
                       **ref, 'protocol_sha256': sha(OUT / 'protocol.json'),
                       'reference_sha256': sha(reference), 'coordinate_sha256': fingerprint(points),
                       'records': {}, 'valid': False, 'reason': 'interrupted_before_completion'}
                write(path, row)
                for cid in order:
                    if check_stop():
                        row['reason'] = check_stop()
                        break
                    start_ticks = monitor.ticks()
                    begin = time.perf_counter()
                    try:
                        result = trajectory(points, seed, models[REFERENCE if cid in PROBES else cid],
                                            PROBES.get(cid, ('A',)), ref['target'], ref['baseline'], aco, plan)
                    except (AssertionError, RuntimeError, ValueError) as error:
                        result = {'seconds': time.perf_counter() - begin, 'failure': True,
                                  'error': repr(error), 'hit': False, 'time_to_target': CAP,
                                  'gap': {cap: None for cap in CUTS}}
                    end_ticks = monitor.ticks()
                    result['cpu_busy'] = 1 - (end_ticks[0] - start_ticks[0]) / max(1, end_ticks[1] - start_ticks[1])
                    row['records'][cid] = result
                    if check_stop():
                        row['reason'] = check_stop()
                    elif result['cpu_busy'] > plan['cpu_limit']:
                        row['reason'] = 'system_cpu'
                    elif pause_once and rows:
                        row['reason'] = 'resume_acceptance_pause'
                    else:
                        write(path, row)
                        continue
                    break
                stop_reason = row['reason']
                if len(row['records']) == len(ids) and stop_reason == 'interrupted_before_completion':
                    row.update(valid=True, reason=None)
                write(path, row)
                if row['valid']:
                    break
                if stop_reason == 'system_cpu':
                    print(f'{stem}: CPU retry {attempt + 1}', flush=True)
                    time.sleep(2)
                else:
                    raise InterruptedError(stop_reason)
            else:
                raise RuntimeError(f'No valid attempt for {stem}')
            write(final, row)
            rows.append(row)
            write(OUT / 'state.json', {'status': 'running', 'stage': split, 'blocks': len(rows),
                                       'total_blocks': len(cases) * 2, 'api_calls': 0})
            print(f'{split} {len(rows)}/{len(cases)*2}: {stem}', flush=True)
    return rows


def stage_analysis(rows, cases, ids, plan):
    draws = bootstrap(cases, plan)
    measurements = {}
    failed = {}
    for cid in ids:
        records = [row['records'][cid] for row in rows]
        failed[cid] = sum(record['failure'] for record in records)
        measurements[cid] = np.array([
            [r['gap']['2s'], r['time_to_target'], r['gap']['5.09s'], float(r['hit'])] for r in records
        ], dtype=float).reshape(len(cases), 2, len(STATISTICS)).mean(axis=1)
    means = {cid: matrix.mean(axis=0) for cid, matrix in measurements.items()}
    boot = {cid: matrix[draws].mean(axis=1) for cid, matrix in measurements.items()}

    def compare(first, second, tail=.05):
        a, b = means[first], means[second]
        sa, sb = boot[first], boot[second]
        estimates = [a[0]-b[0], a[1]/b[1], a[2]-b[2], a[3]-b[3]]
        distributions = [sa[:, 0]-sb[:, 0], sa[:, 1]/sb[:, 1],
                         sa[:, 2]-sb[:, 2], sa[:, 3]-sb[:, 3]]
        return {key: {'estimate': float(value), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
                      'one_sided_bound': float(np.quantile(samples, tail if key == 'H' else 1-tail))}
                for key, value, samples in zip(STATISTICS, estimates, distributions)}

    def dominators(cid, group):
        own = means[cid][:2]
        return [other for other in group if other != cid and not failed[other]
                and np.all(means[other][:2] <= own) and np.any(means[other][:2] < own)]

    overall = {}
    for cid in ids:
        rec = [r['records'][cid] for r in rows]
        overall[cid] = {key: float(value) if np.isfinite(value) else None
                        for key, value in zip(STATISTICS, means[cid])}
        mid = [v['gap']['3.5s'] for v in rec]
        overall[cid].update(failures=failed[cid], hit_count=sum(r['hit'] for r in rec),
                            gap_3p5s=float(np.mean(mid)) if None not in mid else None,
                            dominated_by=dominators(cid, REFS))
    return overall, compare, dominators


def eligible(role, compare, thresholds, confirm=False):
    q, t, f, h = [compare[key]['estimate'] for key in STATISTICS]
    quality_gate = (q <= -thresholds['quality_gain_pp'] and t <= thresholds['quality_time_ratio'])
    speed_gate = (t <= thresholds['speed_ratio'] and q <= thresholds['gap_protection_pp'])
    if f > thresholds['gap_protection_pp'] or h < thresholds['hit_protection']:
        return False
    if not (quality_gate if role == 'quality' else speed_gate):
        return False
    if not confirm:
        return True
    uq, ut, uf, lh = [compare[key]['one_sided_bound'] for key in STATISTICS]
    protected = uf <= thresholds['gap_protection_pp'] and lh >= thresholds['hit_protection']
    if role == 'quality':
        return protected and uq < 0 and ut <= thresholds['quality_time_ratio']
    return protected and ut < 1 and uq <= thresholds['gap_protection_pp']


def summarize(split, rows, ids, plan, frozen=None):
    overall, compare, dominators = stage_analysis(rows, plan['cases'][split], ids, plan)
    thresholds = plan['thresholds']
    candidates = [cid for cid in ids if cid in PROBES and not overall[cid]['failures']]
    comparisons = {cid: {ref: compare(cid, ref) for ref in REFS if not overall[ref]['failures']}
                   for cid in candidates}
    common_ok = all(not overall[cid]['failures'] for cid in REFS)
    roles = {}
    pair = None
    pair_result = None
    if frozen is None and common_ok:
        for role, key in [('quality', 'Q'), ('speed', 'T')]:
            choices = [cid for cid in candidates if not overall[cid]['dominated_by']
                       and eligible(role, comparisons[cid][REFERENCE], thresholds)]
            if choices:
                roles[role] = min(choices, key=lambda cid: overall[cid][key])
        group = [*REFS, *dict.fromkeys(roles.values())]
        frontier = [cid for cid in group if not dominators(cid, group)]
        pairs = []
        for q, t in itertools.permutations(frontier, 2):
            if q in REFS and t in REFS:
                continue
            q_gain, t_ratio = overall[q]['Q'] - overall[t]['Q'], overall[t]['T'] / overall[q]['T']
            if q_gain <= -thresholds['quality_gain_pp'] and t_ratio <= thresholds['speed_ratio']:
                pairs.append((-(int(q in PROBES) + int(t in PROBES)), q_gain, t_ratio, q, t))
        if pairs:
            _, _, _, q, t = min(pairs)
            pair = {'quality': q, 'speed': t}
    elif frozen is not None:
        roles, pair = frozen['roles'], frozen['directed_pair']
        tail = .05 / frozen['bounds_count']
        decisions = {}
        for role, cid in roles.items():
            if not common_ok or cid not in candidates:
                decisions[role] = {'id': cid, 'confirmed': False, 'failure': 'missing valid trajectories'}
                continue
            stats = compare(cid, REFERENCE, tail)
            passed = not overall[cid]['dominated_by'] and eligible(role, stats, thresholds, confirm=True)
            decisions[role] = {'id': cid, 'confirmed': passed, 'comparison': stats}
        if pair:
            q, t = pair['quality'], pair['speed']
            passed_ids = {v['id'] for v in decisions.values() if v['confirmed']}
            if common_ok and all(cid in REFS or cid in candidates for cid in (q, t)):
                q_effect, t_effect = compare(q, t, tail)['Q'], compare(t, q, tail)['T']
                passed = (q_effect['estimate'] <= -thresholds['quality_gain_pp']
                          and t_effect['estimate'] <= thresholds['speed_ratio']
                          and q_effect['one_sided_bound'] < 0 and t_effect['one_sided_bound'] < 1
                          and not dominators(q, ids) and not dominators(t, ids)
                          and all(cid in REFS or cid in passed_ids for cid in (q, t)))
                pair_result = {'quality_delta_pp': q_effect, 'speed_ratio': t_effect, 'confirmed': passed}
    attempts = [read(path) for path in (OUT / split / 'attempts').glob('*.json')]
    result = {
        'api_calls': 0, 'instances': len(plan['cases'][split]), 'seeds_per_instance': 2,
        'blocks': len(rows), 'measurements': len(rows)*len(ids), 'reference_failures': not common_ok,
        'attempt_counts': {reason: sum(a['reason'] == reason for a in attempts)
                           for reason in sorted({a['reason'] for a in attempts if a['reason'] is not None})},
        'measured_seconds': sum(r['seconds'] for a in attempts for r in a['records'].values()),
        'overall': overall, 'versus_references': comparisons, 'roles': roles, 'directed_pair': pair,
    }
    if frozen is not None:
        result.update(confirmation=decisions, pair_confirmation=pair_result,
                      one_sided_quantile_tail=tail)
    write(OUT / split / 'summary.json', result)
    return result


def conclude(history, dev, confirm, previous_elapsed, current_elapsed):
    cross = history['primary']
    signal = [key for key in ('Q', 'T') if cross[key]['cross_seed']['ci95'][1] < 0]
    confirmed = [] if confirm is None else [r['id'] for r in confirm['confirmation'].values() if r['confirmed']]
    if confirm and confirm['pair_confirmation'] and confirm['pair_confirmation']['confirmed']:
        decision = 'quality_speed_tradeoff'
        recommendation = '独立数据支持质量—速度取舍。下一阶段可为四组搜索另立协议。'
    elif confirmed:
        decision = 'confirmed_candidate_only'
        recommendation = '已有候选跨过独立确认门槛。更新强参照，暂缓双目标搜索对照。'
    elif signal:
        decision = 'map_complementarity_candidate'
        recommendation = '历史候选仅显示逐题互补信号。可另设新题验证 EoH-S 式算法选择。'
    else:
        decision = 'stop_current_route'
        recommendation = '本轮证据支持停止此结构探针，暂缓双目标 EoH 和角色路由。'
    output = {
        'api_calls': 0, 'historical_cross_seed_signal': signal, 'development': dev,
        'confirmation': confirm, 'decision': decision, 'confirmed_candidates': list(dict.fromkeys(confirmed)),
        'tracked_session_seconds': previous_elapsed + current_elapsed,
    }
    write(OUT / 'summary.json', output)
    report = ['# TSP400 结构互补实验结论', '',
              '本轮检验现有成员能否逐题互补，以及改变蚁群选边规则能否为强基线增加新选择。',
              'API 调用 0 次。', '', '## 历史候选的跨种子互补', '']
    for key, name, unit in [('Q', '2 秒质量', '个百分点'), ('T', '达标时间', '秒')]:
        oracle, transfer = cross[key]['oracle'], cross[key]['cross_seed']
        low, high = transfer['ci95']
        report.append(f'- {name}。事后逐题选优相对 TUNE_4_10 的平均差为 {oracle["delta"]:+.4f} {unit}。'
                      f'跨种子选择的平均差为 {transfer["delta"]:+.4f} {unit}，'
                      f'95% 区间 [{low:+.4f}, {high:+.4f}]。')
    report.extend(['', '## 新结构的开发集筛选', '',
                   f'12 张新地图，每张两个求解种子，共 {dev["measurements"]} 次有效计时记录。'
                   f'无效或中断块 {dev["attempt_counts"]}。本阶段已记录的轨迹合计 {dev["measured_seconds"]:.1f} 秒。',
                   '', '| 规则 | 2 秒 gap | 达标时间 | 5.09 秒 gap | 命中数 |',
                   '|---|---:|---:|---:|---:|'])
    for cid, stats in dev['overall'].items():
        q, t, f = (f'{stats[k]:.4f}' if stats[k] is not None else '缺失' for k in ('Q', 'T', 'F'))
        report.append(f'| {cid} | {q} | {t} 秒 | {f} | {stats["hit_count"]}/24 |')
    report.extend(['', '相对 TUNE_4_10 的筛选结果。', ''])
    for cid, values in dev['versus_references'].items():
        if REFERENCE not in values:
            continue
        metric = values[REFERENCE]
        report.append(f'- {cid}。2 秒 gap 差 {metric["Q"]["estimate"]:+.4f} 个百分点，'
                      f'达标时间比 {metric["T"]["estimate"]:.4f}，'
                      f'5.09 秒 gap 差 {metric["F"]["estimate"]:+.4f} 个百分点，'
                      f'命中率差 {100*metric["H"]["estimate"]:+.2f} 个百分点。')
    report.extend(['', '## 独立确认与后续决定', ''])
    if confirm is None:
        report.append('开发集没有候选达到晋级要求。协议在此停止，24 张独立确认地图未计时。')
    else:
        report.append(f'独立确认使用 24 张新地图和两个求解种子，共 {confirm["measurements"]} 次记录。'
                      f'无效或中断块 {confirm["attempt_counts"]}。')
        for role, row in confirm['confirmation'].items():
            report.append(f'- {role} 提名 {row["id"]}。{"通过" if row["confirmed"] else "未通过"}。')
    report.extend(['', recommendation,
                   f'累计会话计时约 {(previous_elapsed + current_elapsed)/60:.1f} 分钟。'])
    (OUT / '结论.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


def run(pause_once, resume_requested):
    if resume_requested and not (OUT / 'protocol.json').exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    old_state = read(OUT / 'state.json') if (OUT / 'state.json').exists() else {}
    if old_state.get('status') == 'completed':
        return
    started = time.perf_counter()
    previous_elapsed = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    resume = (OUT / 'resume_acceptance.json').exists()
    saved_before_resume = {}
    if resume:
        saved_before_resume = {str(p): sha(p) for p in (OUT / 'development/raw').glob('*.json')}
    history = history_analysis(plan)
    previous.engine.source = previous.source
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in (*REFS, 'B0', 'SO_05')}
    try:
        with np.load(DATA) as data:
            if not (OUT / 'smoke.json').exists():
                smoke(plan, data, solve, aco, models)
            dev_ids = (*REFS, *PROBES)
            rows = collect('development', dev_ids, plan, data, solve, aco, models, pause_once)
            if resume:
                assert saved_before_resume and all(sha(p) == digest for p, digest in saved_before_resume.items())
                interrupted = [p for p in (OUT / 'development/attempts').glob('*.json')
                               if read(p)['reason'] == 'resume_acceptance_pause']
                assert len(interrupted) == 1
                stopped = read(interrupted[0])
                assert len(stopped['records']) == 1
                recovered = next(r for r in rows if r['case'] == stopped['case'] and r['seed'] == stopped['seed'])
                assert recovered['valid'] and len(recovered['records']) == len(dev_ids)
                write(OUT / 'resume_acceptance.json', {'status': 'verified', 'preserved_blocks': saved_before_resume,
                                                       'interrupted_attempt': str(interrupted[0]),
                                                       'resumed_full_block': recovered['case']})
            dev = summarize('development', rows, dev_ids, plan)
            frozen_path = OUT / 'frozen_nominees.json'
            config_ids = list(dict.fromkeys(dev['roles'].values()))
            expected = {'roles': dev['roles'], 'directed_pair': dev['directed_pair'],
                        'bounds_count': 4*len(dev['roles']) + 2*bool(dev['directed_pair']),
                        'configs': {cid: plan['probes'][cid] for cid in config_ids},
                        'protocol_sha256': sha(OUT / 'protocol.json'),
                        'kernel_sha256': sha(__file__),
                        'base_sha256': sha(plan['reference_sources'][REFERENCE]),
                        'development_sha256': sha(OUT / 'development/summary.json')}
            if frozen_path.exists():
                assert read(frozen_path) == expected
            else:
                write(frozen_path, expected)
            confirm = None
            if config_ids:
                ids = (*REFS, *config_ids)
                independent = collect('confirmation', ids, plan, data, solve, aco, models)
                confirm = summarize('confirmation', independent, ids, plan, expected)
        conclude(history, dev, confirm, previous_elapsed, time.perf_counter()-started)
        write(OUT / 'state.json', {'status': 'completed', 'api_calls': 0, 'development_blocks': len(rows),
                                   'confirmation_blocks': confirm['blocks'] if confirm else 0})
    except InterruptedError as error:
        if str(error) == 'resume_acceptance_pause':
            write(OUT / 'resume_acceptance.json', {'status': 'test_pause'})
        state = read(OUT / 'state.json') if (OUT / 'state.json').exists() else {}
        write(OUT / 'state.json', {**state, 'status': 'paused', 'reason': str(error)})
        print(f'Paused: {error}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-resume', action='store_true', help='Pause during the second block for acceptance')
    mode.add_argument('--resume', action='store_true', help='Continue the frozen protocol')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(args.verify_resume, args.resume)
