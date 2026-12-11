"""Test a stagnation-triggered refinement under the same cap as fixed triggering."""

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

import c_refinement_missed_finalist_retest as prior_retest


previous, last = prior_retest.refine, prior_retest.last
overhead, screen = previous.overhead, previous.screen
search, segmented, pilot, base, runner = prior_retest.search, prior_retest.segmented, prior_retest.pilot, prior_retest.base, prior_retest.runner
read, write, sha, bind, stop = prior_retest.read, prior_retest.write, prior_retest.sha, prior_retest.bind, prior_retest.stop
timing = previous.timing
OUT = prior_retest.OUT.parent / '20261207_自适应精修触发_零API等时对照'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_自适应精修触发等时对照_20261207.txt')
FIXED, ADAPTIVE = 'capped_fixed_150', 'capped_adaptive'
BATCHES = previous.STAGES
CORE = 10


def trigger_reason(mode, elapsed, quiet, rules):
    if mode == 'fixed':
        return 'fixed' if elapsed >= rules['fixed_at'] else None
    if elapsed >= rules['fallback_at']:
        return 'fallback'
    if elapsed >= rules['check_from'] and quiet >= rules['quiet_iterations']:
        return 'stagnation'
    return None


def capped_refine(now, matrix, nearest, routes, events, plan, reason, boundary, quiet):
    start = now()
    deadline = min(start + plan['trigger_rules']['budget'], plan['deadlines']['2s'])
    end_at = {**plan, 'deadlines': {**plan['deadlines'], '2s': deadline}}
    offset = len(events)
    phase = previous.refine(now, boundary, matrix, nearest, routes, events, end_at)
    if phase is None:
        return None
    later = events[offset:]
    timely = [e for e in later if e['seconds'] <= deadline]
    del events[offset:]
    events.extend(timely)
    for event in later[len(timely):]:
        assert event['seconds'] > deadline
        del routes[event['route_key']]
    best = events[-1]
    return {**phase, 'reason': reason, 'boundary': boundary, 'quiet_iterations': quiet,
            'budget_started': start, 'deadline': deadline, 'finished': now(),
            'after_route': best['route_key'], 'after_cost': best['objective'],
            'discarded_over_deadline': len(later) - len(timely)}


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    if 'trigger_mode' not in spec:
        return previous.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)
    mode = spec['trigger_mode']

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
    attempted = False
    while (len(trace) < fixed if fixed is not None else end < timing.CAP) and error is None:
        if fixed is None and not attempted and events and end < plan['deadlines']['2s']:
            quiet = len(trace) - events[-1]['iteration']
            reason = trigger_reason(mode, end, quiet, plan['trigger_rules'])
            if reason:
                attempted = True
                phase = capped_refine(elapsed, matrix, nearest, routes, events, repair_plan, reason, end, quiet)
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
    source = prior_retest.OUT.with_name(prior_retest.OUT.name + '_核心10')
    prior_path = source / 'protocol.json'
    prior = read(prior_path)
    base.timing.verify(prior)
    assert read(source / 'state.json')['status'] == 'completed'
    assert prior['execution_affinity']['windows_logical_processor'] == CORE
    base_controls = prior['controls']
    starting = prior['configs'][base_controls['original_light']]
    assert starting['amount'] == 24 and starting['implementation'] == 'cached_near' and not starting.get('refine_at')
    controls = {**base_controls, 'matched_fixed': FIXED}
    configs = {c: v for c, v in prior['configs'].items() if c not in prior['retest_ids']}
    configs.update({FIXED: {**starting, 'trigger_mode': 'fixed'},
                    ADAPTIVE: {**starting, 'trigger_mode': 'adaptive'}})
    rules = {'fixed_at': 1.5, 'check_from': 1.2, 'fallback_at': 1.7,
             'quiet_iterations': 6, 'budget': .25}

    sizes = {'smoke': 1, **dict.fromkeys(BATCHES, 1), 'holdout': 6}
    maps = base.timing.datasets(DATA, sizes, 9526127000)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {key: base.fingerprint(archive[key]) for key in archive.files}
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
    rng = random.Random(2066120701)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(base.DIST, sizes[stage])
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [2066120800 + 100*i + 2*j + k for k in range(1 if stage == 'smoke' else 2)]
    locked = [Path(__file__), DESIGN, DATA, prior_path, source/'summary.json', source/'retest'/'accepted.json']
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}}, 'maps': maps,
            'batches': list(BATCHES), 'configs': configs, 'controls': controls, 'screen_controls': controls,
            'original_controls': base_controls, 'modes': [ADAPTIVE], 'trigger_rules': rules,
            'bootstrap_seed': 2066120912, 'bootstrap_draws': 20000,
            'deduplicated_against': list(map(str, sorted(history))), 'api_calls': 0}
    write(PLAN, plan)
    return plan


def verify_phase(record, plan, mode):
    phase = record['refinement']
    events = [e for e in record['events'] if e['source'] == 'refine']
    if phase is None:
        assert not events
        return []
    rules = plan['trigger_rules']
    assert phase['reason'] == trigger_reason(mode, phase['boundary'], phase['quiet_iterations'], rules)
    assert phase['boundary'] <= phase['budget_started'] <= phase['started'] < phase['deadline']
    assert phase['deadline'] == min(phase['budget_started'] + rules['budget'], plan['deadlines']['2s'])
    assert phase['finished'] >= phase['started'] and phase['after_cost'] <= phase['before_cost']
    assert all(phase['started'] <= e['seconds'] <= phase['deadline'] for e in events)
    assert all(s['examined'] == 400*(400-3)//2 for s in phase['scans'])
    assert sum(s['accepted'] for s in phase['scans']) == len(events) + phase['discarded_over_deadline']
    assert all(a['objective'] > b['objective'] and a['seconds'] <= b['seconds']
               for a, b in zip(record['events'], record['events'][1:]))
    return events


def smoke(archive, aco, plan):
    checkpoint = OUT / 'acceptance.json'
    if checkpoint.exists():
        assert read(checkpoint)['protocol_sha256'] == sha(PLAN)
        return
    rules = plan['trigger_rules']
    assert trigger_reason('adaptive', 1.19, 100, rules) is None
    assert trigger_reason('adaptive', 1.2, 5, rules) is None
    assert trigger_reason('adaptive', 1.2, 6, rules) == 'stagnation'
    assert trigger_reason('adaptive', 1.7, 0, rules) == 'fallback'
    assert trigger_reason('fixed', 1.49, 100, rules) is None
    assert trigger_reason('fixed', 1.5, 0, rules) == 'fixed'
    ref = {'baseline': 1., 'target': 0.}
    start = plan['configs'][plan['original_controls']['original_light']]
    checks = []
    for case in plan['maps']['smoke']:
        stop()
        points = archive[case['id']]
        seed = case['solver_seeds'][0]
        assert base.fingerprint(points) == case['coordinate_sha256']
        old = overhead.trajectory(points, seed, start, aco, ref, plan, fixed=16)
        new = trajectory(points, seed, plan['configs'][FIXED], aco, ref, plan, fixed=16)
        assert len(old['trace']) == len(new['trace']) == 16 and not old['algorithm_error'] and not new['algorithm_error']
        for key in ('trace', 'repairs', 'events'):
            assert overhead.without_times(old[key]) == overhead.without_times(new[key])
        assert old['routes'] == new['routes']
        row = {'map': case['id'], 'fixed_iteration_parity': True, 'variants': {}}
        for cid in (FIXED, ADAPTIVE):
            test = trajectory(points, seed, plan['configs'][cid], aco, ref, plan)
            assert test['refinement'] and not test['algorithm_error']
            events = verify_phase(test, plan, plan['configs'][cid]['trigger_mode'])
            expected = [e for e in test['events'] if e['seconds'] <= plan['deadlines']['2s']][-1]
            assert test['snapshots']['2s'] == expected
            phase = test['refinement']
            row['variants'][cid] = {'reason': phase['reason'], 'start': phase['started'],
                                    'deadline': phase['deadline'], 'published': len(events)}
        checks.append(row)
    assert all(sum(r['variants'][cid]['published'] for r in checks) > 0 for cid in (FIXED, ADAPTIVE))
    write(checkpoint, {'protocol_sha256': sha(PLAN), 'trigger_boundaries_verified': True, 'maps': checks})
    print('Acceptance passed: both triggers, fixed-iteration parity, capped publication and legal routes.', flush=True)


def screen_run(meter, plan):
    target = OUT / 'screen_summary.json'
    if target.exists():
        result = read(target)
        assert result['protocol_sha256'] == sha(PLAN)
        return result
    ids = [*plan['controls'].values(), ADAPTIVE]
    result = {cid: [] for cid in ids}
    cases = []
    for i, stage in enumerate(BATCHES):
        write(OUT / 'state.json', {'status': 'running', 'stage': 'screen',
                                   'completed_batches': i, 'api_calls': 0})
        group = plan['maps'][stage]
        rows = meter.evaluate(OUT / 'screen', group, ids, plan['configs'], 8*i)
        for cid in ids:
            result[cid].extend(rows[cid])
        cases.extend(group)
        print(f'{stage}: accepted {sum(map(len, rows.values()))} timings.', flush=True)
    assert sum(map(len, result.values())) == 192
    summary = bind(screen.summarize, OUT=OUT, PLAN=PLAN)(result, cases, plan)
    summary['trigger_diagnostics'] = {}
    for cid in (FIXED, ADAPTIVE):
        trials = [r['result'] for r in result[cid]]
        phases = []
        count = hits = 0
        for trial in trials:
            events = verify_phase(trial, plan, plan['configs'][cid]['trigger_mode'])
            phase = trial['refinement']
            if phase is not None:
                phases.append(phase)
                count += bool(events)
                hits += bool(trial['hit'] and trial['hit_seconds'] <= phase['started'])
        summary['trigger_diagnostics'][cid] = {
            'reasons': dict(Counter(p['reason'] for p in phases)), 'switches': len(phases),
            'runs_improved': count, 'hits_before_switch': hits,
            'mean_start_seconds': float(np.mean([p['started'] for p in phases])) if phases else None,
            'mean_elapsed_seconds': float(np.mean([p['finished']-p['budget_started'] for p in phases])) if phases else None,
            'discarded': sum(p['discarded_over_deadline'] for p in phases),
        }
    write(target, summary)
    return summary


def report(result):
    lines = ['# 自适应精修触发等时对照', '',
             '固定限时版和自适应版都使用同一构造器、全量 2-opt 与 0.25 秒有效精修上限。全程零 API。', '',
             '| 阶段 | 配置 | 2 秒 gap | 达标时间（秒） | 最终 gap | 达标率 |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    labels = {'double_repair': '原精修强参照', 'original_light': '原轻量近邻',
              'prior_pareto': 'f34c0223be', 'prior_so': 'c2cd1c7b8d',
              'matched_fixed': '固定触发限时版'}
    plan = read(PLAN)
    names = {cid: labels.get(role, cid[:10]) for role, cid in plan['controls'].items()}
    names[ADAPTIVE] = '自适应触发版'
    for stage in ('screen', 'holdout'):
        data = result.get(stage)
        if data is None:
            continue
        for cid, s in data['scores'].items():
            quality = f"{s['Q']:.4f}" if s['Q'] is not None else '—'
            final = f"{s['F']:.4f}" if s['F'] is not None else '—'
            lines.append(f"| {stage} | {names[cid]} | {quality} | {s['T']:.4f} | {final} | {s['H']:.1%} |")
    lines.extend(['', '固定与自适应触发的配对效果、原参照对比和触发日志见 summary.json。',
                  ('自适应触发方案通过筛选及独立复验。' if result['confirmed'] else
                   '自适应触发方案未达到完整的晋级条件。'), ''])
    (OUT / '结论.md').write_text('\n'.join(lines), encoding='utf-8')


def run(plan):
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Adaptive refinement comparison already completed.', flush=True)
        return
    started = time.perf_counter()
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    if not status.exists():
        write(status, {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
    try:
        with np.load(DATA, allow_pickle=False) as archive, np.load(search.calibration.previous.DATA, allow_pickle=False) as sentinel:
            smoke(archive, aco, plan)
            meter = Measurements(archive, plan, solve, aco, models)
            initial = screen_run(meter, plan)
            allowed = ADAPTIVE in initial['qualified']
            frozen = {'protocol_sha256': sha(PLAN), 'screen_sha256': sha(OUT / 'screen_summary.json'),
                      'selected': ADAPTIVE if allowed else None,
                      'config': plan['configs'][ADAPTIVE] if allowed else None}
            lockfile = OUT / 'frozen_trigger.json'
            if lockfile.exists():
                assert read(lockfile) == frozen
            else:
                write(lockfile, frozen)
            holdout = None
            if allowed:
                ids = [*plan['controls'].values(), ADAPTIVE]
                write(status, {'status': 'running', 'stage': 'holdout', 'candidates': len(ids), 'api_calls': 0})
                print('Adaptive trigger frozen; 24-map independent holdout opened.', flush=True)
                calibrated = bind(last.calibrated, OUT=OUT, PLAN=PLAN, CORE=CORE)
                holdout = calibrated('holdout', lambda location: last.independent(location, meter, plan, plan['configs'], ids),
                                     sentinel, aco, plan)
        confirmed = bool(holdout and holdout['comparisons'][ADAPTIVE]['practical_confirmed'])
        result = {'protocol_sha256': sha(PLAN), 'screen': initial, 'holdout': holdout, 'confirmed': confirmed, 'api_calls': 0}
        write(OUT / 'summary.json', result)
        report(result)
        write(status, {'status': 'completed', 'screen_batches': 4, 'holdout_completed': holdout is not None,
                       'confirmed': confirmed, 'api_calls': 0})
        print(f'Adaptive refinement comparison complete. Confirmed: {confirmed}', flush=True)
    except InterruptedError as exc:
        write(status, {**read(status), 'status': 'paused', 'reason': str(exc)})
        print(f'Paused: {exc}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-started})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            segmented.pinned.set_process_core(CORE)
            screen.previous.set_highqos()
            print(f'Frozen adaptive-refinement protocol. Power: {segmented.power_status()}', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()

