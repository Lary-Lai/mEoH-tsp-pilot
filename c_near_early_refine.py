"""Test a timed switch from ACO construction to thorough 2-opt refinement."""

from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import c_near_single_restart as previous


last, overhead, screen = previous.last, previous.overhead, previous.screen
search, segmented, pilot, base, runner = previous.search, previous.segmented, previous.pilot, previous.base, previous.runner
read, write, sha, bind, stop = previous.read, previous.write, previous.sha, previous.bind, previous.stop
timing = pilot.frozen.frozen
OUT = previous.OUT.parent / '20261206_轻量近邻提前精修_零API等时筛选'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_轻量近邻提前精修等时对照_20261206.txt')
STAGES = previous.STAGES
SWITCHES = {'refine_150': 1.5, 'refine_175': 1.75}


def refine(now, origin, matrix, nearest, routes, events, plan):
    """Modify the published answer only. Clock includes pair enumeration and validation."""
    deadline = plan['deadlines']['2s']
    started = now()
    if started >= deadline:
        return None
    pairs = timing.diagnostic.legal_pairs(len(matrix))

    def best_pair(matrix, route, _nearest, _count):
        deltas = timing.prior.changes(matrix, route, pairs)
        index = int(np.argmin(deltas))
        return pairs, pairs[index], float(deltas[index])

    attempt = bind(timing.attempt_repair, best_pair=best_pair)
    source = events[-1]
    ordinal = source['iteration']
    key, cost = source['route_key'], source['objective']
    scans = []
    while now() < deadline:
        info, improved = attempt(matrix, np.asarray(routes[key]), nearest, cost, plan)
        if improved is not None:
            cost, route = improved
            key = f'{ordinal}:refine{len(scans) + 1}'
            routes[key] = route
            published = now()
            events.append({'iteration': ordinal, 'route_key': key, 'objective': cost,
                           'seconds': published, 'source': 'refine'})
        else:
            published = now()
        scans.append({'examined': info['evaluated'], 'accepted': improved is not None,
                      'finished': published})
        if improved is None:
            break
    return {'requested_switch': origin, 'started': started, 'finished': now(),
            'before_route': source['route_key'], 'before_cost': source['objective'],
            'after_route': key, 'after_cost': cost, 'scans': scans,
            'stop': 'local_optimum_or_validation' if scans and not scans[-1]['accepted'] else 'deadline'}


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    if 'refine_at' not in spec:
        return overhead.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)
    switch = spec['refine_at']

    class CachedACO(overhead.FastNearMoves, aco):
        def __init__(self, distances, heuristic):
            super().__init__(distances, heuristic, n_ants=plan['ants'])
            self.cache_near(distances, spec['amount'])

    runner.seed_all(seed)
    started = time.perf_counter()

    def elapsed():
        return time.perf_counter() - started

    distances = runner.distances(points)
    matrix = distances.astype(np.float32)
    params = {**{k: spec[k] for k in pilot.PARAMS}, 'style': 'adaptive_distance',
              'rank_blend': 0., 'far_floor': 0.}
    heuristic = base.build_heuristic(distances, lambda d: base.previous.engine.score(params, d), 'B',
                                     {**plan, 'neighbors': spec['neighbors'], 'far_multiplier': spec['far_multiplier']})
    solver = CachedACO(matrix, heuristic)
    before = elapsed()
    nearest = timing.neighbor_table(matrix, plan['directed_neighbors'])
    prep = elapsed() - before
    repair_plan = {**plan, 'pairs_per_repair': spec['pairs_per_repair']}
    trace, events, repairs, routes = [], [], [], {}
    raw_best = published = math.inf
    end, error, phase = elapsed(), None, None
    while (len(trace) < fixed if fixed is not None else end < timing.CAP) and error is None:
        if fixed is None and phase is None and switch is not None and events and switch <= end < plan['deadlines']['2s']:
            phase = refine(elapsed, switch, matrix, nearest, routes, events, repair_plan)
            published = events[-1]['objective']
            end = elapsed()
            if end >= timing.CAP:
                break
        ordinal = len(trace) + 1
        cost = float(solver.run(1))
        if not math.isfinite(cost) or cost <= 0:
            error = {'reason': 'invalid_aco_objective', 'iteration': ordinal, 'objective': repr(cost)}
            break
        new = cost < raw_best
        if new:
            raw_best = cost
            raw_name = f'{ordinal}:raw'
            routes[raw_name] = solver.shortest_path.tolist()
        end = elapsed()
        trace.append({'iteration': ordinal, 'objective': cost, 'route_key': raw_name, 'seconds': end})
        if cost < published:
            events.append({**trace[-1], 'source': 'raw'})
            published = cost
        if fixed is None and end >= timing.CAP:
            break
        if new:
            input_name, input_cost = raw_name, cost
            for step in range(1, spec['repair_steps'] + 1):
                repair_started = elapsed()
                try:
                    info, improved = timing.attempt_repair(matrix, np.asarray(routes[input_name]), nearest,
                                                            input_cost, repair_plan)
                except RuntimeError as exc:
                    if not str(exc).startswith('Directed screening supplied only '):
                        raise
                    error = {'reason': str(exc), 'iteration': ordinal, 'route_key': input_name, 'step': step}
                    break
                contribution = improved is not None and improved[0] < published
                name = f'{ordinal}:repair' if step == 1 else f'{ordinal}:repair2'
                if improved is not None:
                    routes[name] = improved[1]
                end = elapsed()
                repairs.append({**info, 'iteration': ordinal, 'step': step, 'input_route_key': input_name,
                                'output_route_key': name if improved is not None else None,
                                'seconds': end, 'duration': end - repair_started, 'published': contribution})
                if contribution:
                    published = improved[0]
                    events.append({'iteration': ordinal, 'objective': published, 'route_key': name,
                                   'seconds': end, 'source': 'repair'})
                if improved is None or (fixed is None and end >= timing.CAP):
                    break
                input_name, input_cost = name, improved[0]
        if fixed is not None:
            trace[-1]['pheromone_sha256'] = base.hashlib.sha256(solver.pheromone.numpy().tobytes()).hexdigest()
    end = elapsed()
    for event in events:
        base.audit_route(routes[event['route_key']], event['objective'], matrix)
    return {'trace': trace, 'events': events, 'repairs': repairs, 'routes': routes, 'seconds': end,
            'neighbor_table_seconds': prep, 'algorithm_error': error, 'refinement': phase,
            'fallback_moves': solver.fallback_moves, 'total_moves': solver.total_moves,
            **pilot.frozen.prior.score_events(events, trace, ref)}


class Measurements(last.Measurements):
    timed_block = bind(pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    prior = read(previous.PLAN)
    base.timing.verify(prior)
    assert read(previous.OUT / 'state.json')['status'] == 'completed'
    start = prior['configs'][prior['controls'][search.REF]]
    assert start['implementation'] == 'cached_near' and start['amount'] == 24
    configs = {k: v for k, v in prior['configs'].items() if k not in prior['modes']}
    configs.update({cid: {**start, 'refine_at': at} for cid, at in SWITCHES.items()})

    sizes = {'smoke': 1, **dict.fromkeys(STAGES, 1), 'holdout': 6}
    maps = base.timing.datasets(DATA, sizes, 9026126000)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {k: base.fingerprint(archive[k]) for k in archive.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 44
    history = {Path(p).resolve() for p in prior['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(x) in fresh for x in points.reshape(-1, 400, 2)), path
    rng = random.Random(2016120601)
    for i, (stage, group) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in group) == dict.fromkeys(base.DIST, sizes[stage])
        rng.shuffle(group)
        for j, case in enumerate(group):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [2016120700 + 100*i + 2*j + k for k in range(1 if stage == 'smoke' else 2)]
    locked = [Path(__file__), DESIGN, DATA, previous.PLAN, previous.OUT / 'summary.json',
              previous.OUT / '计时验收.json', Path(timing.diagnostic.__file__)]
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}}, 'maps': maps,
            'batches': list(STAGES), 'configs': configs, 'modes': list(SWITCHES),
            'bootstrap_seed': 2016120812, 'deduplicated_against': list(map(str, sorted(history))),
            'api_calls': 0}
    write(PLAN, plan)
    return plan


def check_phase(record, switch, deadline):
    phase = record['refinement']
    steps = [e for e in record['events'] if e['source'] == 'refine']
    if phase is None:
        assert not steps
        return []
    assert switch <= phase['started'] < deadline and phase['started'] <= phase['finished']
    assert phase['after_cost'] <= phase['before_cost']
    assert all(x['examined'] == 400 * (400 - 3) // 2 for x in phase['scans'])
    assert len(steps) == sum(x['accepted'] for x in phase['scans'])
    assert all(a['objective'] > b['objective'] and a['seconds'] <= b['seconds']
               for a, b in zip(record['events'], record['events'][1:]))
    for step in steps:
        assert phase['started'] <= step['seconds'] <= phase['finished']
    return steps


def smoke(archive, aco, plan):
    output = OUT / 'acceptance.json'
    if output.exists():
        assert read(output)['protocol_sha256'] == sha(PLAN)
        return
    start = plan['configs'][plan['controls'][search.REF]]
    ref = {'baseline': 1., 'target': 0.}
    before = {'seconds': 1.999, 'objective': 5., 'source': 'raw'}
    after = {'seconds': 2.001, 'objective': 4., 'source': 'refine'}
    assert pilot.frozen.prior.score_events([before, after], [], ref)['snapshots']['2s'] == before
    checks = []
    for case in plan['maps']['smoke']:
        stop()
        points, seed = archive[case['id']], case['solver_seeds'][0]
        assert base.fingerprint(points) == case['coordinate_sha256']
        old = overhead.trajectory(points, seed, start, aco, ref, plan, fixed=16)
        new = trajectory(points, seed, {**start, 'refine_at': None}, aco, ref, plan, fixed=16)
        assert len(old['trace']) == 16 and not old['algorithm_error'] and not new['algorithm_error']
        for key in ('trace', 'repairs', 'events'):
            assert overhead.without_times(old[key]) == overhead.without_times(new[key])
        for key in ('routes', 'total_moves', 'fallback_moves'):
            assert old[key] == new[key]
        records = {}
        for cid, switch in SWITCHES.items():
            result = trajectory(points, seed, plan['configs'][cid], aco, ref, plan)
            assert not result['algorithm_error'] and result['refinement']
            events = check_phase(result, switch, plan['deadlines']['2s'])
            records[cid] = {'start': result['refinement']['started'], 'steps': len(events),
                            'scans': len(result['refinement']['scans'])}
        checks.append({'map': case['id'], 'parity_when_disabled': True, 'timed_switches': records})
    assert all(sum(row['timed_switches'][cid]['steps'] for row in checks) > 0 for cid in SWITCHES)
    write(output, {'protocol_sha256': sha(PLAN), 'late_event_cutoff_passed': True, 'maps': checks})
    print('Acceptance passed: baseline parity, legal refinements, and no early credit for late results.', flush=True)


def screen_run(meter, plan):
    output = OUT / 'screen_summary.json'
    if output.exists():
        result = read(output)
        assert result['protocol_sha256'] == sha(PLAN)
        return result
    ids = [*plan['controls'].values(), *SWITCHES]
    records = {cid: [] for cid in ids}
    cases = []
    for i, stage in enumerate(STAGES):
        write(OUT / 'state.json', {'status': 'running', 'stage': 'screen',
                                   'completed_batches': i, 'api_calls': 0})
        group = plan['maps'][stage]
        measured = meter.evaluate(OUT / 'screen', group, ids, plan['configs'], 8*i)
        for cid, rows in measured.items():
            records[cid].extend(rows)
        cases.extend(group)
        print(f'{stage}: accepted {sum(map(len, measured.values()))} timings.', flush=True)
    summarize = bind(screen.summarize, OUT=OUT, PLAN=PLAN)
    result = summarize(records, cases, plan)
    mechanism = {}
    for cid, switch in SWITCHES.items():
        rows = [row['result'] for row in records[cid]]
        executed, improved, scans, accepted, prior_hits = [], 0, 0, 0, 0
        deadline = plan['deadlines']['2s']
        for row in rows:
            steps = check_phase(row, switch, deadline)
            phase = row['refinement']
            if phase is not None:
                executed.append(phase)
                prior_hits += bool(row['hit'] and row['hit_seconds'] <= phase['started'])
                improved += any(step['seconds'] <= deadline for step in steps)
                scans += len(phase['scans'])
                accepted += len(steps)
        mechanism[cid] = {'switches': len(executed), 'runs_with_improvement_by_2s': improved,
                          'hits_before_switch': prior_hits, 'full_scans': scans, 'accepted_steps': accepted,
                          'mean_start_seconds': float(np.mean([e['started'] for e in executed])) if executed else None,
                          'mean_phase_seconds': float(np.mean([e['finished']-e['started'] for e in executed])) if executed else None}
    result['refinement_mechanism'] = mechanism
    write(output, result)
    return result


def freeze(report, plan):
    def rank(cid):
        comparison = report['comparisons'][cid]
        point = comparison['point']
        ratios = {'quality': point['quality_gain_pp'] / plan['confirm_thresholds']['quality_pp'],
                  'speed': point['speed_saving'] / plan['confirm_thresholds']['speed_saving']}
        return max(ratios[direction] for direction in comparison['directions'])

    selected = min(report['qualified'], key=lambda cid: (-rank(cid), SWITCHES[cid]), default=None)
    frozen = {'protocol_sha256': sha(PLAN), 'screen_sha256': sha(OUT / 'screen_summary.json'),
              'selected': selected, 'config': plan['configs'][selected] if selected else None}
    output = OUT / 'frozen_refinement.json'
    if output.exists():
        assert read(output) == frozen
    else:
        write(output, frozen)
    return selected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            segmented.pinned.set_process_core(last.CORE)
            screen.previous.set_highqos()
            print(f'Frozen refinement protocol. Power: {segmented.power_status()}', flush=True)
            execute = bind(previous.previous.run, OUT=OUT, PLAN=PLAN, DATA=DATA, Measurements=Measurements,
                           smoke=smoke, screen_run=screen_run, freeze=freeze)
            execute(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
