"""Screen reinforcement of new edges in repaired tours, with a sealed holdout."""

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

import c_fast_near_equal_budget as last


overhead = last.previous
screen = overhead.previous
search, segmented, pilot, base, runner = last.search, last.segmented, last.pilot, last.base, last.runner
timing = pilot.frozen.frozen
read, write, sha = last.read, last.write, last.sha
stop, bind = last.stop, last.bind
OUT = last.OUT.parent / '20261205_轻量近邻修后路线反馈_零API筛选'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_修后路线反馈机制筛选_20261205.txt')
FEEDBACK = {'feedback_05': .5, 'feedback_10': 1.0}
BATCHES = tuple(f'batch{i}' for i in range(1, 5))


def edges(route):
    return {(min(a, b), max(a, b)) for a, b in zip(route, [*route[1:], route[0]])}


def reinforce(matrix, raw_route, improved_route, length, coefficient, verify):
    added = sorted(edges(improved_route) - edges(raw_route))
    assert added
    u, v = torch.as_tensor(added, dtype=torch.long).T
    weight = coefficient / length
    expected = None
    if verify:
        state = torch.random.get_rng_state()
        expected = matrix.clone()
        for a, b in added:
            assert a != b and 0 <= a < b < len(raw_route)
            expected[a, b] += weight
            expected[b, a] += weight
    matrix[u, v] += weight
    matrix[v, u] += weight
    if verify:
        assert torch.equal(expected, matrix)
        assert torch.equal(state, torch.random.get_rng_state())
    return added, weight, expected


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    if 'feedback' not in spec:
        return overhead.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)

    class FeedbackACO(overhead.FastNearMoves, aco):
        def __init__(self, distances, heuristic):
            super().__init__(distances, heuristic, n_ants=plan['ants'])
            self.cache_near(distances, spec['amount'])

    runner.seed_all(seed)
    started = time.perf_counter()
    distances = runner.distances(points)
    ds32 = distances.astype(np.float32)
    score = {**{k: spec[k] for k in pilot.PARAMS}, 'style': 'adaptive_distance',
             'rank_blend': 0., 'far_floor': 0.}
    heuristic = base.build_heuristic(distances, lambda d: base.previous.engine.score(score, d),
                                     'B', {**plan, 'neighbors': spec['neighbors'],
                                           'far_multiplier': spec['far_multiplier']})
    solver = FeedbackACO(ds32, heuristic)
    before = time.perf_counter()
    nearest = timing.neighbor_table(ds32, plan['directed_neighbors'])
    prep_seconds = time.perf_counter() - before
    repair_plan = {**plan, 'pairs_per_repair': spec['pairs_per_repair']}
    trace, events, repairs, feedback, routes = [], [], [], [], {}
    raw_best = published = math.inf
    elapsed, error = time.perf_counter() - started, None
    expected, readbacks = None, 0
    while (len(trace) < fixed if fixed is not None else elapsed < timing.CAP) and error is None:
        if expected is not None:
            assert torch.equal(solver.pheromone, expected)
            expected = None
            readbacks += 1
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
        elapsed = time.perf_counter() - started
        trace.append({'iteration': ordinal, 'objective': cost, 'route_key': raw_name, 'seconds': elapsed})
        if cost < published:
            events.append({**trace[-1], 'source': 'raw'})
            published = cost
        if fixed is None and elapsed >= timing.CAP:
            break
        if new:
            input_name, input_cost = raw_name, cost
            best_repair = None
            for step in range(1, spec['repair_steps'] + 1):
                repair_started = time.perf_counter()
                try:
                    info, improved = timing.attempt_repair(
                        ds32, np.asarray(routes[input_name]), nearest, input_cost, repair_plan)
                except RuntimeError as exc:
                    if not str(exc).startswith('Directed screening supplied only '):
                        raise
                    error = {'reason': str(exc), 'iteration': ordinal, 'route_key': input_name, 'step': step}
                    break
                contribution = improved is not None and improved[0] < published
                name = f'{ordinal}:repair' if step == 1 else f'{ordinal}:repair2'
                if improved is not None:
                    routes[name] = improved[1]
                elapsed = time.perf_counter() - started
                repairs.append({**info, 'iteration': ordinal, 'step': step, 'input_route_key': input_name,
                                'output_route_key': name if improved is not None else None,
                                'seconds': elapsed, 'duration': elapsed - (repair_started - started),
                                'published': contribution})
                if contribution:
                    published = improved[0]
                    best_repair = name
                    events.append({'iteration': ordinal, 'objective': published, 'route_key': name,
                                   'seconds': elapsed, 'source': 'repair'})
                if improved is None or (fixed is None and elapsed >= timing.CAP):
                    break
                input_name, input_cost = name, improved[0]
            if spec['feedback'] and best_repair and (fixed is not None or elapsed < timing.CAP):
                feedback_started = time.perf_counter()
                added, increment, expected = reinforce(solver.pheromone, routes[raw_name], routes[best_repair],
                                                       published, spec['feedback'], fixed is not None)
                elapsed = time.perf_counter() - started
                feedback.append({'iteration': ordinal, 'raw_route_key': raw_name,
                                 'repair_route_key': best_repair, 'length': published,
                                 'edges': added, 'increment': increment,
                                 'duration': elapsed - (feedback_started - started)})
        if fixed is not None:
            trace[-1]['pheromone_sha256'] = base.hashlib.sha256(solver.pheromone.numpy().tobytes()).hexdigest()
    elapsed = time.perf_counter() - started
    for event in events:
        base.audit_route(routes[event['route_key']], event['objective'], ds32)
    return {'trace': trace, 'events': events, 'repairs': repairs, 'routes': routes, 'seconds': elapsed,
            'neighbor_table_seconds': prep_seconds, 'algorithm_error': error,
            'feedback': feedback, 'verified_readbacks': readbacks,
            'fallback_moves': solver.fallback_moves, 'total_moves': solver.total_moves,
            **pilot.frozen.prior.score_events(events, trace, ref)}


class Measurements(last.Measurements):
    timed_block = bind(pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(last.PLAN)
    base.timing.verify(old)
    assert read(last.OUT / 'state.json')['status'] == 'completed'
    previous_nominees = read(last.OUT / 'frozen_nominees.json')['nominees']
    so, pareto = previous_nominees['pair2']['SO'], previous_nominees['pair3']['PARETO']
    assert so['id'].startswith('c2cd1c7b8d') and pareto['id'].startswith('f34c0223be')
    assert all(pilot.identifier(n['spec']) == n['id'] for n in (so, pareto))
    start_id = old['controls'][search.REF]
    start = old['configs'][start_id]
    controls = {search.REF: start_id, 'prior_pareto': pareto['id'], 'prior_so': so['id']}
    configs = {**old['configs'], so['id']: so['spec'], pareto['id']: pareto['spec'],
               **{k: {**start, 'feedback': value} for k, value in FEEDBACK.items()}}

    masks = {'smoke': 1, **dict.fromkeys(BATCHES, 1), 'holdout': 6}
    maps = base.timing.datasets(DATA, masks, 8826125000)
    with np.load(DATA, allow_pickle=False) as dataset:
        fingerprints = {k: base.fingerprint(dataset[k]) for k in dataset.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 44
    history = {Path(p).resolve() for p in old['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as dataset:
            for key in dataset.files:
                try:
                    points = dataset[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in points.reshape(-1, 400, 2)), path
    rng = random.Random(1996120501)
    for i, (stage, group) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in group) == dict.fromkeys(base.DIST, masks[stage])
        rng.shuffle(group)
        for j, case in enumerate(group):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [1996120600 + 100*i + 2*j + k for k in range(2 if stage != 'smoke' else 1)]
    locked = [Path(__file__), Path(last.__file__), DESIGN, DATA, last.PLAN,
              last.OUT / 'summary.json', last.OUT / 'frozen_nominees.json', last.OUT / '计时验收.json']
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'maps': maps, 'batches': list(BATCHES), 'controls': controls, 'screen_controls': controls,
            'configs': configs, 'modes': list(FEEDBACK), 'bootstrap_seed': 1996120712,
            'deduplicated_against': list(map(str, sorted(history))), 'api_calls': 0}
    write(PLAN, plan)
    return plan


def smoke(archive, aco, plan):
    path = OUT / 'acceptance.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    results = []
    start = plan['configs'][plan['controls'][search.REF]]
    ref = {'baseline': 1., 'target': 0.}
    for case in plan['maps']['smoke']:
        stop()
        points = archive[case['id']]
        assert base.fingerprint(points) == case['coordinate_sha256']
        seed = case['solver_seeds'][0]
        original = overhead.trajectory(points, seed, start, aco, ref, plan, fixed=16)
        disabled = trajectory(points, seed, {**start, 'feedback': 0.}, aco, ref, plan, fixed=16)
        assert not original['algorithm_error'] and not disabled['algorithm_error']
        for key in ('trace', 'repairs', 'events'):
            assert overhead.without_times(original[key]) == overhead.without_times(disabled[key]), key
        for key in ('routes', 'fallback_moves', 'total_moves'):
            assert original[key] == disabled[key], key
        assert not disabled['feedback']
        row = {}
        for cid, coefficient in FEEDBACK.items():
            result = trajectory(points, seed, plan['configs'][cid], aco, ref, plan, fixed=16)
            assert len(result['trace']) == 16 and not result['algorithm_error'] and result['feedback']
            first = result['feedback'][0]['iteration']
            a = overhead.without_times(original['trace'][:first])
            b = overhead.without_times(result['trace'][:first])
            assert a[:-1] == b[:-1]
            assert a[-1]['objective'] == b[-1]['objective']
            assert a[-1]['pheromone_sha256'] != b[-1]['pheromone_sha256']
            assert result['verified_readbacks'] == sum(f['iteration'] < 16 for f in result['feedback'])
            assert result['verified_readbacks'] > 0
            assert len({f['iteration'] for f in result['feedback']}) == len(result['feedback'])
            for f in result['feedback']:
                expected = edges(result['routes'][f['repair_route_key']]) - edges(result['routes'][f['raw_route_key']])
                assert set(f['edges']) == expected and f['increment'] == coefficient / f['length']
                repaired = [r for r in result['repairs'] if r['iteration'] == f['iteration'] and r['published']]
                assert repaired[-1]['output_route_key'] == f['repair_route_key']
            row[cid] = {'first_iteration': first, 'feedbacks': len(result['feedback']),
                        'verified_readbacks': result['verified_readbacks']}
        results.append({'map': case['id'], 'seed': seed, 'zero_trajectory_equal': True, 'modes': row})
    write(path, {'protocol_sha256': sha(PLAN), 'fixed_iterations': 16, 'maps': results})
    print('Acceptance passed: zero feedback matches frozen solver, changed edges and next-iteration readbacks verified.', flush=True)


def screen_run(meter, plan):
    report = OUT / 'screen_summary.json'
    if report.exists():
        saved = read(report)
        assert saved['protocol_sha256'] == sha(PLAN)
        return saved
    ids = [*plan['controls'].values(), *FEEDBACK]
    records = {cid: [] for cid in ids}
    cases = []
    for i, batch in enumerate(BATCHES):
        write(OUT / 'state.json', {'status': 'running', 'stage': 'screen',
                                   'completed_batches': i, 'api_calls': 0})
        group = plan['maps'][batch]
        data = meter.evaluate(OUT / 'screen', group, ids, plan['configs'], 8*i)
        for cid in ids:
            records[cid].extend(data[cid])
        cases.extend(group)
        print(f'Screen {batch} accepted: {sum(map(len, data.values()))} runs.', flush=True)
    summarize = bind(screen.summarize, OUT=OUT, PLAN=PLAN)
    result = summarize(records, cases, plan)
    result['feedback_mechanism'] = {
        cid: {'mean_count': float(np.mean([len(r['result']['feedback']) for r in records[cid]])),
              'mean_total_seconds': float(np.mean([sum(f['duration'] for f in r['result']['feedback'])
                                                   for r in records[cid]]))}
        for cid in FEEDBACK
    }
    write(report, result)
    return result


def freeze(report, plan):
    def score(cid):
        data = report['comparisons'][cid]
        point = data['point']
        ratios = {'quality': point['quality_gain_pp'] / plan['confirm_thresholds']['quality_pp'],
                  'speed': point['speed_saving'] / plan['confirm_thresholds']['speed_saving']}
        return max(ratios[d] for d in data['directions'])

    selected = min(report['qualified'], key=lambda cid: (-score(cid), FEEDBACK[cid]), default=None)
    frozen = {'protocol_sha256': sha(PLAN), 'screen_sha256': sha(OUT / 'screen_summary.json'),
              'selected': selected, 'config': plan['configs'][selected] if selected else None}
    path = OUT / 'frozen_feedback.json'
    if path.exists():
        assert read(path) == frozen
    else:
        write(path, frozen)
    return selected


def run(plan):
    state = OUT / 'state.json'
    if state.exists() and read(state)['status'] == 'completed':
        print('Feedback experiment already completed.', flush=True)
        return
    start_time = time.perf_counter()
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    if not state.exists():
        write(state, {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            smoke(archive, aco, plan)
            meter = Measurements(archive, plan, solve, aco, models)
            screening = screen_run(meter, plan)
            selected = freeze(screening, plan)
            holdout = None
            if selected:
                write(state, {'status': 'running', 'stage': 'holdout', 'selected': selected, 'api_calls': 0})
                print(f'{selected} frozen. Holdout opens on 24 new maps.', flush=True)
                ids = [*plan['controls'].values(), selected]
                holdout = last.independent(OUT / 'holdout', meter, plan, plan['configs'], ids)
        qualified = bool(holdout and holdout['comparisons'][selected]['practical_confirmed'])
        result = {'protocol_sha256': sha(PLAN), 'selected': selected, 'screen': screening, 'holdout': holdout,
                  'recommended_for_search': qualified, 'api_calls': 0}
        write(OUT / 'summary.json', result)
        write(state, {'status': 'completed', 'screen_batches': 4, 'holdout_completed': holdout is not None,
                      'selected': selected, 'recommended_for_search': qualified, 'api_calls': 0})
        print(f'Feedback experiment complete. Recommended for search: {qualified}', flush=True)
    except InterruptedError as exc:
        write(state, {**read(state), 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter() - start_time})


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
            print(f'Frozen route-feedback protocol. Power: {segmented.power_status()}', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
