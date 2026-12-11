"""Test repair timing policies on paired, fresh TSP400 cases without API calls."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_start_zero_api_screen as previous
from final_archive import Evaluation, freeze
import numpy as np
import torch

frozen, base, runner, prior = previous.frozen, previous.base, previous.runner, previous.prior
read, write, sha = previous.read, previous.write, previous.sha
save_block, load_block = previous.save_block, previous.load_block
C, A = previous.C, previous.A
EARLY, GAIN = 'early_dense', 'gain_trigger'
ARMS = (C, EARLY, GAIN, A)
NEW = (EARLY, GAIN)
OUT = previous.OUT.parent / '20261203_从C出发的修路时机对照'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_从C出发的修路时机对照_20261203.txt')
TOTAL = 32


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(previous.PLAN)
    base.timing.verify(old)
    assert read(previous.OUT / 'state.json')['status'] == 'completed'
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    parts = base.timing.datasets(DATA, {'schedule_smoke': 1, 'schedule1': 2, 'schedule2': 2}, 8026120300)
    smoke, first, second = (parts[k] for k in ('schedule_smoke', 'schedule1', 'schedule2'))
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {name: base.fingerprint(archive[name]) for name in archive.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == 20
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    array = archive[name]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in array.reshape(-1, 400, 2)), path
    order_seed = 1896120301
    rng = random.Random(order_seed)
    labels = list(ARMS)
    rng.shuffle(labels)
    orders = [[labels[(i+j)%4] for j in (0, 1, 3, 2)] for i in range(4)]
    for i, batch in enumerate((first, second)):
        for j, dist in enumerate(base.DIST):
            maps = [c for c in batch if c['dist'] == dist]
            assert len(maps) == 2
            shuffled = list(orders)
            rng.shuffle(shuffled)
            for k, case in enumerate(maps):
                case['blocks'] = [{'seed': 1896120400+50*i+4*j+2*k+l, 'order': shuffled[2*k+l]}
                                  for l in range(2)]
        rng.shuffle(batch)
        balance = Counter((arm, pos) for case in batch for b in case['blocks']
                          for pos, arm in enumerate(b['order']))
        assert len(balance) == 16 and set(balance.values()) == {4}
    for i, case in enumerate(smoke):
        case['blocks'] = [{'seed': 1896120900+i*10+j, 'order': orders[j]} for j in range(2)]
    for case in (*first, *second, *smoke):
        case['coordinate_seed'] = case.pop('seed')+3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
    settings = {arm: {**old['arms'][A if arm == A else C],
                       'schedule': arm if arm in NEW else 'always'} for arm in ARMS}
    locked = [Path(__file__), DESIGN, previous.PLAN, DATA]
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'source_protocol_sha256': sha(previous.PLAN), 'maps': {'batch1': first, 'batch2': second, 'smoke': smoke},
            'references': {k: old['references'][k] for k in (base.REFERENCE, 'B0', 'SO_05')},
            'arms': settings, 'order_seed': order_seed, 'replay_order': [C, EARLY, GAIN], 'replay_checkpoints': [2, 3],
            'deduplicated_against': [str(p) for p in sorted(history)],
            'early_iterations': 24, 'late_stride': 2, 'relative_gain_threshold': .0025,
            'pairs_per_repair': 256, 'bootstrap_seed': 1896120333, 'api_calls': 0}
    write(PLAN, plan)
    return plan


def should_repair(schedule, ordinal, late_updates, cost, last_attempt, plan):
    if schedule == EARLY:
        return ordinal <= plan['early_iterations'] or late_updates % plan['late_stride'] == 0
    if schedule == GAIN and last_attempt is not None:
        return (last_attempt-cost)/last_attempt >= plan['relative_gain_threshold']
    return True


def trajectory(points, seed, score, aco, arm, ref, plan, fixed=None):
    settings = plan['arms'][arm]
    runner.seed_all(seed)
    started = time.perf_counter()
    distances = runner.distances(points)
    ds32 = distances.astype(np.float32)
    h = base.build_heuristic(distances, score, 'B' if settings['near'] else 'A', plan)
    solver = aco(ds32, h, n_ants=plan['ants'])
    before = time.perf_counter()
    nearest = frozen.neighbor_table(ds32, plan['directed_neighbors'])
    prep_seconds = time.perf_counter()-before
    trace, events, repairs, routes = [], [], [], {}
    raw_best = published = math.inf
    elapsed, error = time.perf_counter()-started, None
    late_updates, last_attempt = 0, None
    while (len(trace) < fixed if fixed is not None else elapsed < frozen.CAP):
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
        if fixed is None and elapsed >= frozen.CAP:
            break
        if new:
            late_updates += int(ordinal > plan['early_iterations'])
        if new and should_repair(settings['schedule'], ordinal, late_updates, cost, last_attempt, plan):
            repair_started = time.perf_counter()
            last_attempt = cost
            try:
                info, improved = frozen.attempt_repair(ds32, np.asarray(routes[raw_name]), nearest, cost, plan)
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
            'neighbor_table_seconds': prep_seconds, 'algorithm_error': error, **prior.score_events(events, trace, ref)}


def pause_reason():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def measure(folder, case, block, archive, models, solve, aco, plan, test_pause=False):
    points, seed, order = archive[case['id']], block['seed'], block['order']
    assert base.fingerprint(points) == case['coordinate_sha256']
    tag = frozen.identity(case, seed, sha(PLAN))
    name = frozen.block_path(case, seed)
    ref_path = folder / 'references' / name
    if ref_path.exists():
        ref = load_block(ref_path, tag)
    else:
        if reason := pause_reason():
            raise InterruptedError(reason)
        b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        target_seed = seed+plan['target_seed_offset']
        goal = solve(points, target_seed, models['SO_05'], aco, max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'],
               'target': goal['trace'][-1]['objective'], 'target_seed': target_seed}
        assert all(math.isfinite(ref[k]) and ref[k] > 0 for k in ('baseline', 'target'))
        save_block(ref_path, ref)
    tag = {**tag, 'reference_sha256': sha(ref_path)}
    final = folder / 'raw' / name
    if final.exists():
        row = load_block(final, tag)
        assert row['reason'] is None and row['order'] == order and set(row['records']) == set(ARMS)
        return row
    for attempt in range(plan['attempt_limit']):
        if reason := pause_reason():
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
            if reason := pause_reason():
                row['reason'] = reason
                break
            before = base.monitor.ticks()
            record = trajectory(points, seed, models[base.REFERENCE], aco, arm, ref, plan)
            after = base.monitor.ticks()
            busy = 1-(after[0]-before[0])/max(1, after[1]-before[1])
            row['records'][arm] = {**record, 'cpu_busy': busy}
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


def verify_triggers(record, mode, plan, timed):
    refreshes = [row for i, row in enumerate(record['trace']) if
                 (i == 0 or row['objective'] < record['trace'][i-1]['objective'])
                 and (not timed or row['seconds'] < frozen.CAP)]
    if mode == EARLY:
        split = plan['early_iterations']
        first = [r for r in refreshes if r['iteration'] <= split]
        late = [r for r in refreshes if r['iteration'] > split]
        expected = first+late[plan['late_stride']-1::plan['late_stride']]
    elif mode == GAIN:
        expected = []
        for r in refreshes:
            if not expected or ((expected[-1]['objective']-r['objective'])/expected[-1]['objective']
                                >= plan['relative_gain_threshold']):
                expected.append(r)
    else:
        expected = refreshes
    assert [r['iteration'] for r in expected] == [r['iteration'] for r in record['repairs']]


def validate(archive, models, solve, aco, plan):
    path = OUT / 'acceptance'
    prior.prior.folders(path)
    verified = path / 'verified.json'
    if verified.exists():
        assert read(verified)['protocol_sha256'] == sha(PLAN)
        return
    smoke = plan['maps']['smoke'][0]
    first, second = smoke['blocks']
    evidence = path / 'rule_checks.json'
    if not evidence.exists():
        args = (archive[smoke['id']], first['seed'], models[base.REFERENCE], aco)
        ref = {'baseline': 1, 'target': 0}
        records = {arm: trajectory(*args, arm, ref, plan, fixed=48) for arm in ARMS}
        def untime(rows):
            return [{k: v for k, v in r.items() if k not in
                     ('seconds', 'duration', 'selection_seconds', 'swap_seconds')} for r in rows]
        def raw(r):
            return [(s['objective'], r['routes'][s['route_key']], s['pheromone_sha256']) for s in r['trace']]
        assert all(len(v['trace']) == 48 and not v['algorithm_error'] for v in records.values())
        for arm in (C, A):
            original = previous.panel.trajectory(*args, plan['arms'][arm], ref, plan, fixed=48)
            assert raw(original) == raw(records[arm])
            assert untime(original['repairs']) == untime(records[arm]['repairs'])
            assert original['routes'] == records[arm]['routes']
        for arm in ARMS:
            if arm != A:
                assert raw(records[arm]) == raw(records[C])
            verify_triggers(records[arm], plan['arms'][arm]['schedule'], plan, timed=False)
        assert should_repair(EARLY, 24, 0, 100, None, plan)
        assert not should_repair(EARLY, 25, 1, 99, 100, plan)
        assert should_repair(EARLY, 28, 2, 98, 100, plan)
        assert not should_repair(GAIN, 10, 0, 99.8, 100, plan)
        assert should_repair(GAIN, 12, 0, 99.74, 100, plan)
        write(evidence, {'fixed_iterations': 48, 'frozen_controls_match': True,
                         'new_schedules_preserve_raw_construction': True, 'triggers_verified': True})
    measure(path, smoke, first, archive, models, solve, aco, plan)
    complete = path / 'raw' / frozen.block_path(smoke, first['seed'])
    marker = path / 'paused.json'
    if not marker.exists():
        try:
            measure(path, smoke, second, archive, models, solve, aco, plan, test_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(complete)})
            raise
        raise AssertionError('Expected interrupted smoke block')
    resumed = measure(path, smoke, second, archive, models, solve, aco, plan)
    pauses = [r for p in (path / 'attempts').glob('*.json')
              if (r := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(pauses) == len(pauses[0]['records']) == 1 and resumed['attempt'] > pauses[0]['attempt']
    assert resumed['order'] == pauses[0]['order'] and read(marker)['first_sha256'] == sha(complete)
    write(verified, {'protocol_sha256': sha(PLAN), 'rule_checks_sha256': sha(evidence),
                     'completed_block_sha256': sha(complete), 'replacement_attempt': resumed['attempt']})
    print('Acceptance complete: frozen controls, trigger schedules, and checkpoint.', flush=True)


def collect(archive, models, solve, aco, plan):
    folder = OUT / 'screen'
    prior.prior.folders(folder)
    blocks = []
    for batch in ('batch1', 'batch2'):
        for case in plan['maps'][batch]:
            for block in case['blocks']:
                blocks.append(measure(folder, case, block, archive, models, solve, aco, plan))
                count = len(blocks)
                write(OUT / 'state.json', {'status': 'running', 'batch': batch, 'blocks': count,
                                           'total': TOTAL, 'api_calls': 0})
                if count == 1 or count % 4 == 0:
                    print(f'Schedule experiment: {count}/{TOTAL} paired blocks', flush=True)
    assert len(blocks) == len(list((folder / 'raw').glob('*.json'))) == TOTAL
    return blocks


def stats(blocks, plan):
    folder = OUT / 'screen'
    batch_by_case = {case['id']: batch for batch in ('batch1', 'batch2') for case in plan['maps'][batch]}
    rows = []
    for block in blocks:
        batch = batch_by_case[block['identity']['map']]
        for arm in ARMS:
            record = block['records'][arm]
            if not record['algorithm_error']:
                verify_triggers(record, plan['arms'][arm]['schedule'], plan, timed=True)
            item = frozen.row_metrics(block, arm)
            assert item['cpu_busy'] <= plan['cpu_limit']
            rows.append({'batch': batch, **item,
                         'repairs_by_2s': sum(r['seconds'] <= 2 for r in record['repairs']),
                         'repair_seconds_by_2s': sum(r['duration'] for r in record['repairs'] if r['seconds'] <= 2)})
    keyed = {(r['map'], r['seed'], r['arm']): r for r in rows}
    assert len(keyed) == len(rows) == 128
    cols = (*frozen.CORE, *frozen.COSTS, 'repairs_by_2s', 'repair_seconds_by_2s')
    maps = []
    for name in ('batch1', 'batch2'):
        for case in plan['maps'][name]:
            for arm in ARMS:
                group = [keyed[(case['id'], b['seed'], arm)] for b in case['blocks']]
                maps.append({'batch': name, 'map': case['id'], 'dist': case['dist'], 'arm': arm,
                             **previous.averages(group, cols), 'failures': sum(r['failure'] for r in group),
                             'hits': sum(r['H'] for r in group)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', maps)
    result = {}
    for name in ('batch1', 'batch2', 'pooled'):
        subset = [r for r in maps if name == 'pooled' or r['batch'] == name]
        grouped = {arm: [r for r in subset if r['arm'] == arm] for arm in ARMS}
        overall = {arm: {**previous.averages(g, cols), 'failures': sum(r['failures'] for r in g),
                         'hits': sum(r['hits'] for r in g)} for arm, g in grouped.items()}
        cases = plan['maps']['batch1']+plan['maps']['batch2'] if name == 'pooled' else plan['maps'][name]
        draws = base.bootstrap(cases, plan)
        metrics = ('Q', 'T', 'F', 'H', 'repair_triggers', 'repair_seconds', 'repairs_by_2s', 'repair_seconds_by_2s')
        v = {arm: {k: np.array([r[k] for r in g], dtype=float) for k in metrics} for arm, g in grouped.items()}
        versus = {}
        for arm, x in v.items():
            versus[arm] = {}
            for ref in (C, A):
                y = v[ref]
                versus[arm][ref] = {'G2_pp': runner.stats(y['Q']-x['Q'], draws),
                                    'T_ratio': runner.stats(x['T'], draws, y['T']),
                                    'G_final_pp': runner.stats(y['F']-x['F'], draws),
                                    'H_delta_pp': runner.stats(100*(x['H']-y['H']), draws),
                                    **{k+'_saved': runner.stats(y[k]-x[k], draws) for k in metrics[4:]}}
        candidates = [Evaluation(a, r['Q'], r['T']) for a, r in overall.items()
                      if r['Q'] is not None and r['F'] is not None and not r['failures']]
        result[name] = {'overall': overall, 'comparisons': versus, 'point_frontier': freeze(candidates)['front']}
    invalid = Counter(reason for path in (folder / 'attempts').glob('*.json')
                      if (reason := read(path)['row']['reason']) is not None)
    return result, dict(invalid)


def decision(scores, rounds, plan):
    t = plan['thresholds']
    pooled = scores['pooled']
    def estimate(group, arm, ref, name):
        val = scores[group]['comparisons'][arm][ref][name]
        return val['estimate'] if val else math.nan
    result = {}
    for arm in NEW:
        q = estimate('pooled', arm, C, 'G2_pp')
        rc = estimate('pooled', arm, C, 'T_ratio')
        ra = estimate('pooled', arm, A, 'T_ratio')
        validity = all(not pooled['overall'][a]['failures'] and pooled['overall'][a]['Q'] is not None
                       and pooled['overall'][a]['F'] is not None for a in (arm, C, A))
        quality = q >= t['quality_pp'] and rc <= t['quality_time_cap']
        speed = ra <= t['speed_ratio'] and q >= -t['speed_quality_loss_pp']
        guard = (estimate('pooled', arm, C, 'G_final_pp') >= -t['last_loss_pp'] and
                 estimate('pooled', arm, C, 'H_delta_pp') >= -t['hit_loss_pp'])
        frontier = {b: arm in scores[b]['point_frontier'] for b in rounds}
        pareto = {b: arm in steps[-1]['pareto_only'] for b, steps in rounds.items()}
        quality_both = all(estimate(b, arm, C, 'G2_pp') > 0 for b in rounds)
        speed_both = all(estimate(b, arm, A, 'T_ratio') < 1 for b in rounds)
        result[arm] = {'valid': validity, 'quality_amplitude': quality, 'speed_amplitude': speed, 'guards': guard,
                       'frontier_by_batch': frontier, 'pareto_only_final_by_batch': pareto,
                       'quality_direction_both': quality_both, 'speed_direction_both': speed_both,
                       'promoted': validity and guard and all(frontier.values()) and all(pareto.values()) and
                       ((quality and quality_both) or (speed and speed_both))}
    promoted = [a for a, check in result.items() if check['promoted']]
    return {'promoted': bool(promoted), 'candidates': promoted, 'by_candidate': result}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Schedule experiment already completed.', flush=True)
        return 0
    started = time.perf_counter()
    earlier = sum(read(path)['seconds'] for path in OUT.glob('session_*.json'))
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            validate(archive, models, solve, aco, plan)
            blocks = collect(archive, models, solve, aco, plan)
        scores, invalid = stats(blocks, plan)
        rounds = previous.replay(scores, plan)
        gate = decision(scores, rounds, plan)
        write(OUT / 'parent_replay.json', rounds)
        write(OUT / 'screen_decision.json', gate)
        write(OUT / 'summary.json', {'protocol_sha256': sha(PLAN), 'scores': scores, 'decision': gate,
                                     'invalid_attempts': invalid, 'maps': 16, 'blocks': TOTAL,
                                     'measurements': 128, 'api_calls': 0,
                                     'session_seconds': earlier+time.perf_counter()-started})
        write(status, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'api_calls': 0})
        print(f'Schedule comparison complete. Promoted: {gate["promoted"]}', flush=True)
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
