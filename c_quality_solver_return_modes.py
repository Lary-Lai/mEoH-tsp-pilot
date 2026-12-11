"""Compare real early returns and two-second quality returns for two frozen solvers."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_quality_single_route_blocks as prior

p, fused = prior.p, prior.fused
OUT = prior.OUT.with_name('20261210_快速返回与两秒精修_实际停止规则')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
IDS = ('original_fast', 'block2_fast', 'original_quality', 'block2_quality')
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(prior.PLAN)
    p.base.timing.verify(source)
    summary = p.read(prior.OUT/'summary.json')
    assert p.read(prior.STATE)['status'] == 'completed'
    assert summary['protocol_sha256'] == p.sha(prior.PLAN)
    finalist = p.read(prior.OUT/'frozen_finalists.json')['configs']['single_block2']
    assert finalist == source['configs']['single_block2']
    assert 'single_block2' in summary['confirmed_quality_candidates']
    ref = source['quality_controls'][0]
    assert source['configs'][ref]['refine_at'] == finalist['refine_at'] == 1.5
    configs = {**source['configs'], **{
        cid: {**(finalist if cid.startswith('block2') else source['configs'][ref]),
              'return_mode': 'fast' if cid.endswith('_fast') else 'quality'} for cid in IDS}}
    maps = p.base.timing.datasets(DATA, {'smoke': 1, **{f'confirm{i}': 1 for i in range(1, 7)}}, 12226121000)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 28
    history = {file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(history - {DATA.resolve()}):
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), file
    rng = random.Random(2376121001)
    for i, cases in enumerate(maps.values()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2376121200 + 100*i + 2*j + k for k in range(2)]
    locked = [Path(__file__), DATA, prior.PLAN, prior.OUT/'summary.json', prior.OUT/'frozen_finalists.json']
    plan = {**source, 'files': {**source['files'], **{str(file): p.sha(file) for file in locked}},
            'maps': maps, 'configs': configs, 'return_ids': list(IDS),
            'return_caps': {'fast': 1.25, 'quality': 2.0},
            'return_rule': 'Fast stops at the first legal publication at the common target or at 1.25 s. '
                           'Quality stops at 2.0 s. A move crossing the cap never changes the returned route.',
            'short_cap_basis': 'Both confirmed source solvers reached target by 1.25 s in 45/48 archived runs.',
            'return_gates': {'max_fast_time_ratio': 1.05, 'max_hit_drop': .05, 'max_fast_quality_drop_pp': .25,
                             'min_quality_gain_pp': .25, 'min_speed_saving_for_split': .10},
            'bootstrap_seed': 2376121020, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    mode = spec['return_mode']
    cap = plan['return_caps'][mode]
    early = fixed is None and mode == 'fast'
    timing = p.previous.timing
    native = fused.transfer.prior.fallback_solver(aco, spec['fallback_mode'])

    class Solver(fused.move_class, native):
        def __init__(self, distances, heuristic):
            super().__init__(distances, heuristic, n_ants=plan['ants'])
            self.cache_near(distances, spec['amount'])

    p.runner.seed_all(seed)
    began = time.perf_counter()

    def elapsed():
        return time.perf_counter() - began

    distances = p.runner.distances(points)
    matrix = distances.astype(p.np.float32)
    params = {**{key: spec[key] for key in p.pilot.PARAMS}, 'style': 'adaptive_distance',
              'rank_blend': 0., 'far_floor': 0.}
    heuristic = p.base.build_heuristic(distances, lambda d: p.base.previous.engine.score(params, d), 'B',
                                       {**plan, 'neighbors': spec['neighbors'], 'far_multiplier': spec['far_multiplier']})
    solver = Solver(matrix, heuristic)
    nearest = timing.neighbor_table(matrix, plan['directed_neighbors'])
    repair_plan = {**plan, 'pairs_per_repair': spec['pairs_per_repair']}
    events, trace, routes, repairs = [], [], {}, []
    phase, reached, error = None, False, None
    best_raw = math.inf

    def publish(ordinal, key, cost, stamp, origin):
        nonlocal reached
        if (not events or cost < events[-1]['objective']) and (fixed is not None or stamp <= cap):
            events.append({'iteration': ordinal, 'route_key': key, 'objective': cost,
                           'seconds': stamp, 'source': origin})
            reached = early and cost <= ref['target']

    while (len(trace) < fixed if fixed is not None else elapsed() < cap) and not reached:
        switch = spec['refine_at']
        if fixed is None and mode == 'quality' and phase is None and events and switch <= elapsed() < cap:
            if spec.get('block_sizes'):
                assert spec['block_sizes'] == [2]

                def move(matrix, route, cost, epsilon):
                    updated = prior.prior.relocate_city(matrix, route, cost, epsilon)
                    if updated is None and elapsed() < cap:
                        return prior.relocate_block(matrix, route, cost, epsilon, 2)
                    return updated

                polish = p.bind(prior.prior.polish, relocate_city=move)
                phase = polish(elapsed, switch, matrix, nearest, routes, events, repair_plan, [], True)
            else:
                phase = p.previous.refine(elapsed, switch, matrix, nearest, routes, events, repair_plan)
            if elapsed() >= cap:
                break
        ordinal = len(trace) + 1
        cost = float(solver.run(1))
        if not math.isfinite(cost) or cost <= 0:
            error = 'invalid_aco_objective'
            break
        new = cost < best_raw
        if new:
            best_raw, raw_name = cost, f'{ordinal}:raw'
            routes[raw_name] = solver.shortest_path.tolist()
        stamp = elapsed()
        trace.append({'iteration': ordinal, 'objective': cost, 'route_key': raw_name, 'seconds': stamp})
        publish(ordinal, raw_name, cost, stamp, 'raw')
        if reached or (fixed is None and stamp >= cap):
            break
        if new:
            name = raw_name
            for step in range(1, spec['repair_steps'] + 1):
                info, improved = timing.attempt_repair(matrix, p.np.asarray(routes[name]), nearest, cost, repair_plan)
                stamp = elapsed()
                repairs.append({'iteration': ordinal, 'step': step, 'accepted': info['accepted'], 'seconds': stamp})
                if improved is None or (fixed is None and stamp > cap):
                    break
                cost, route = improved
                name = f'{ordinal}:repair' if step == 1 else f'{ordinal}:repair2'
                routes[name] = route
                publish(ordinal, name, cost, stamp, 'repair')
                if reached:
                    break
        if fixed is not None:
            trace[-1]['pheromone_sha256'] = p.base.hashlib.sha256(solver.pheromone.numpy().tobytes()).hexdigest()
    if fixed is None:
        while events and events[-1]['seconds'] > cap:
            events.pop()
    returned = events[-1] if events else None
    if returned:
        p.base.audit_route(routes[returned['route_key']], returned['objective'], matrix)
    returned_at = elapsed()
    reason = 'target' if reached else ('iteration_limit' if fixed is not None else 'deadline')
    return {'events': events, 'trace': trace, 'routes': routes, 'repairs': repairs,
            'seconds': returned_at, 'returned': returned, 'stop_reason': reason, 'refinement': phase,
            'algorithm_error': error, 'deadline_overrun': max(0., returned_at-cap) if fixed is None else 0.,
            **p.pilot.frozen.prior.score_events(events, trace, ref)}


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def acceptance(meter, plan):
    out = OUT/'acceptance.json'
    if out.exists():
        assert p.read(out)['protocol_sha256'] == p.sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    points, seed = meter.archive[case['id']], case['solver_seeds'][0]
    configs = plan['configs']
    impossible, easy = {'baseline': 1., 'target': 0.}, {'baseline': 1., 'target': 1e6}
    source = fused.trajectory(points, seed, configs['original_quality'], meter.aco, impossible, plan, fixed=8)
    signature = lambda result: [(r['objective'], r['route_key'], r['pheromone_sha256']) for r in result['trace']]
    checks = {}
    for cid in IDS:
        stop()
        config = configs[cid]
        fixed = trajectory(points, seed, config, meter.aco, impossible, plan, fixed=8)
        assert not fixed['algorithm_error'] and signature(fixed) == signature(source)
        assert fixed['routes'] == source['routes']
        real = trajectory(points, seed, config, meter.aco, easy, plan)
        assert not real['algorithm_error'] and real['returned']
        if config['return_mode'] == 'fast':
            assert real['stop_reason'] == 'target' and len(real['trace']) == 1 and not real['repairs']
            assert real['returned'] == real['hit_event'] and real['seconds'] < plan['return_caps']['fast']
        else:
            assert real['stop_reason'] == 'deadline' and real['refinement'] and real['seconds'] >= 2
        checks[cid] = {'stop_reason': real['stop_reason'], 'seconds': real['seconds']}
    timed_out = trajectory(points, seed, configs['block2_fast'], meter.aco, impossible, plan)
    assert timed_out['stop_reason'] == 'deadline' and not timed_out['hit'] and timed_out['returned']
    assert timed_out['returned']['seconds'] <= plan['return_caps']['fast'] <= timed_out['seconds']
    p.write(out, {'protocol_sha256': p.sha(PLAN), 'fixed_iterations_identical': 8,
                  'actual_returns': checks, 'timeout_return_legal': True})
    print('Acceptance passed: fixed-iteration parity, immediate target return and timed fallback.', flush=True)


def compare(rows, cases, plan):
    groups = defaultdict(list)
    for row in rows:
        groups[row['candidate'], row['map']].append(row)
    assert len(groups) == len(IDS)*len(cases) and all(len(values) == 2 for values in groups.values())
    assert all(not row['failure'] for row in rows)
    draws = p.base.bootstrap(cases, plan)
    values = {cid: {key: p.np.asarray([p.np.mean([row[key] for row in groups[cid, case['id']]])
                                      for case in cases]) for key in ('Q', 'H', 'return_seconds')}
              for cid in IDS}

    def paired(new, old):
        a, b = values[new], values[old]
        return {'quality_gain_pp': p.runner.stats(b['Q']-a['Q'], draws),
                'return_time_ratio': p.runner.stats(a['return_seconds'], draws, b['return_seconds']),
                'hit_change': p.runner.stats(a['H']-b['H'], draws)}

    fast = paired('block2_fast', 'original_fast')
    quality = paired('block2_quality', 'original_quality')
    service = paired('block2_quality', 'block2_fast')
    means = {cid: {**{key: float(data.mean()) for key, data in values[cid].items()},
                   'max_overrun': max(row['deadline_overrun'] for row in rows if row['candidate'] == cid),
                   'stops': dict(Counter(row['stop_reason'] for row in rows if row['candidate'] == cid))}
             for cid in IDS}
    g = plan['return_gates']
    guard = (fast['hit_change']['ci95'][0] >= -g['max_hit_drop']
             and fast['quality_gain_pp']['ci95'][0] >= -g['max_fast_quality_drop_pp'])
    fast_retained = guard and fast['return_time_ratio']['ci95'][1] <= g['max_fast_time_ratio']
    improves = quality['quality_gain_pp']
    quality_confirmed = (improves['estimate'] >= g['min_quality_gain_pp'] and improves['ci95'][0] > 0
                         and quality['hit_change']['ci95'][0] >= -g['max_hit_drop'])
    time = fast['return_time_ratio']
    original_faster = (time['estimate'] >= 1/(1-g['min_speed_saving_for_split']) and time['ci95'][0] > 1
                       and fast['hit_change']['ci95'][1] <= g['max_hit_drop']
                       and fast['quality_gain_pp']['ci95'][1] <= g['max_fast_quality_drop_pp'])
    return {'measurements': len(rows), 'maps': len(cases), 'means': means, 'block2_vs_original_fast': fast,
            'block2_vs_original_quality': quality, 'block2_quality_vs_own_fast': service,
            'fast_retained': bool(fast_retained), 'quality_confirmed': bool(quality_confirmed),
            'one_solver_two_modes_supported': bool(fast_retained and quality_confirmed),
            'distinct_algorithms_supported': bool(original_faster and quality_confirmed)}


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    rows, cases = [], []
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        acceptance(meter, plan)
        for i, (stage, batch) in enumerate((k, v) for k, v in plan['maps'].items() if k.startswith('confirm')):
            p.write(STATE, {'status': 'running', 'stage': 'confirmation', 'completed_batches': i, 'api_calls': 0})
            records = meter.evaluate(OUT/'confirmation', batch, list(IDS), plan['configs'], i*3)
            entries = p.pilot.metric_rows(records, {c['id']: c for c in batch})
            for row, raw in zip(entries, (item for cid in records for item in records[cid])):
                result = raw['result']
                assert row['candidate'] == raw['identity']['candidate']
                assert result['returned'] == result['snapshots']['2s']
                row.update(return_seconds=result['seconds'], deadline_overrun=result['deadline_overrun'],
                           stop_reason=result['stop_reason'])
            rows.extend(entries)
            cases.extend(batch)
            print(f'{stage}: {len(entries)} accepted actual returns.', flush=True)
    p.runner.csv_atomic(OUT/'per_seed.csv', rows)
    summary = compare(rows, cases, plan)
    p.write(OUT/'summary.json', {**summary, 'protocol_sha256': p.sha(PLAN), 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'confirmation', 'api_calls': 0,
                   'measurements': len(rows), 'one_solver_two_modes_supported': summary['one_solver_two_modes_supported']})


if __name__ == '__main__':
    p.bind(prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
