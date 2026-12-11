"""Paired zero-API screen of two repairs and stronger near-neighbor construction."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_repair_schedule_screen as last
from final_archive import Evaluation, freeze
import numpy as np
import torch

frozen, base, runner, prior = last.frozen, last.base, last.runner, last.prior
read, write, sha = last.read, last.write, last.sha
save_block, load_block = last.save_block, last.load_block
C, A = last.C, last.A
QUALITY, SPEED = 'double_repair', 'strong_near'
ARMS, NEW = (C, QUALITY, SPEED, A), (QUALITY, SPEED)
OUT = last.OUT.parent / '20261203_两次定向换边与近邻构造加强'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_两次定向换边与近邻构造加强_20261203.txt')
TOTAL = 32


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(last.PLAN)
    base.timing.verify(old)
    assert read(last.OUT / 'state.json')['status'] == 'completed'
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    parts = base.timing.datasets(DATA, {'mechanism_smoke': 1, 'mechanism1': 2, 'mechanism2': 2}, 8126120300)
    smoke, first, second = (parts[k] for k in ('mechanism_smoke', 'mechanism1', 'mechanism2'))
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
    order_seed = 1906120301
    rng = random.Random(order_seed)
    labels = list(ARMS)
    rng.shuffle(labels)
    orders = [[labels[(i+j)%4] for j in (0, 1, 3, 2)] for i in range(4)]
    for i, batch in enumerate((first, second)):
        for j, dist in enumerate(base.DIST):
            maps = [case for case in batch if case['dist'] == dist]
            assert len(maps) == 2
            shuffled = list(orders)
            rng.shuffle(shuffled)
            for k, case in enumerate(maps):
                case['blocks'] = [{'seed': 1906120400+50*i+4*j+2*k+l, 'order': shuffled[2*k+l]}
                                  for l in range(2)]
        rng.shuffle(batch)
        balance = Counter((arm, pos) for case in batch for b in case['blocks']
                          for pos, arm in enumerate(b['order']))
        assert len(balance) == 16 and set(balance.values()) == {4}
    for i, case in enumerate(smoke):
        case['blocks'] = [{'seed': 1906120900+i*10+j, 'order': orders[j]} for j in range(2)]
    for case in (*first, *second, *smoke):
        case['coordinate_seed'] = case.pop('seed')+3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
    assert old['far_multiplier'] == .5 and old['pairs_per_repair'] == 256
    settings = {a: {'near': a != A, 'far_multiplier': .25 if a == SPEED else .5,
                    'repair_steps': 2 if a == QUALITY else 1} for a in ARMS}
    locked = [Path(__file__), DESIGN, last.PLAN, DATA]
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'source_protocol_sha256': sha(last.PLAN), 'maps': {'batch1': first, 'batch2': second, 'smoke': smoke},
            'arms': settings, 'order_seed': order_seed, 'replay_order': [C, QUALITY, SPEED], 'replay_checkpoints': [2, 3],
            'deduplicated_against': [str(p) for p in sorted(history)],
            'bootstrap_seed': 1906120333, 'api_calls': 0}
    write(PLAN, plan)
    return plan


def trajectory(points, seed, score, aco, arm, ref, plan, fixed=None):
    settings = plan['arms'][arm]
    runner.seed_all(seed)
    started = time.perf_counter()
    distances = runner.distances(points)
    ds32 = distances.astype(np.float32)
    h = base.build_heuristic(distances, score, 'B' if settings['near'] else 'A',
                             {**plan, 'far_multiplier': settings['far_multiplier']})
    solver = aco(ds32, h, n_ants=plan['ants'])
    before = time.perf_counter()
    nearest = frozen.neighbor_table(ds32, plan['directed_neighbors'])
    prep_seconds = time.perf_counter()-before
    trace, events, repairs, routes = [], [], [], {}
    raw_best = published = math.inf
    elapsed, error = time.perf_counter()-started, None
    while (len(trace) < fixed if fixed is not None else elapsed < frozen.CAP) and error is None:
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
            input_name, input_cost = raw_name, cost
            for step in range(1, settings['repair_steps']+1):
                repair_started = time.perf_counter()
                try:
                    info, improved = frozen.attempt_repair(
                        ds32, np.asarray(routes[input_name]), nearest, input_cost, plan)
                except RuntimeError as exc:
                    if not str(exc).startswith('Directed screening supplied only '):
                        raise
                    error = {'reason': str(exc), 'iteration': ordinal, 'route_key': input_name, 'step': step}
                    break
                contribution = improved is not None and improved[0] < published
                output_name = f'{ordinal}:repair' if step == 1 else f'{ordinal}:repair2'
                if improved is not None:
                    routes[output_name] = improved[1]
                elapsed = time.perf_counter()-started
                repairs.append({**info, 'iteration': ordinal, 'step': step, 'input_route_key': input_name,
                                'output_route_key': output_name if improved is not None else None,
                                'seconds': elapsed, 'duration': elapsed-(repair_started-started),
                                'published': contribution})
                if contribution:
                    published = improved[0]
                    events.append({'iteration': ordinal, 'objective': published, 'route_key': output_name,
                                   'seconds': elapsed, 'source': 'repair'})
                if improved is None or (fixed is None and elapsed >= frozen.CAP):
                    break
                input_name, input_cost = output_name, improved[0]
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


def verify_repairs(record, steps, plan, timed):
    trace, repairs = record['trace'], record['repairs']
    refreshes = [r for i,r in enumerate(trace) if (i == 0 or r['objective'] < trace[i-1]['objective'])
                 and (not timed or r['seconds'] < frozen.CAP)]
    assert [r['iteration'] for r in repairs if r['step'] == 1] == [r['iteration'] for r in refreshes]
    assert all(r['evaluated'] == plan['pairs_per_repair'] for r in repairs)
    for i, item in enumerate(repairs):
        if item['step'] == 2:
            first = repairs[i-1]
            assert steps == 2 and first['accepted'] and first['step'] == 1
            assert first['iteration'] == item['iteration'] and first['seconds'] <= item['seconds']
            assert item['input_route_key'] == first['output_route_key']
        elif steps == 2 and item['accepted'] and (not timed or item['seconds'] < frozen.CAP):
            assert repairs[i+1]['iteration'] == item['iteration'] and repairs[i+1]['step'] == 2
    assert [(r['output_route_key'], r['seconds']) for r in repairs if r['published']] == [
        (e['route_key'], e['seconds']) for e in record['events'] if e['source'] == 'repair']


def validate(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    prior.prior.folders(folder)
    final = folder / 'verified.json'
    if final.exists():
        assert read(final)['protocol_sha256'] == sha(PLAN)
        return
    smoke = plan['maps']['smoke'][0]
    first, second = smoke['blocks']
    checks = folder / 'rule_checks.json'
    if not checks.exists():
        coords, seed, score = archive[smoke['id']], first['seed'], models[base.REFERENCE]
        args, ref = (coords, seed, score, aco), {'baseline': 1, 'target': 0}
        old = read(last.PLAN)
        records = {arm: trajectory(*args, arm, ref, plan, fixed=48) for arm in ARMS}
        def raw(record):
            return [(s['objective'], record['routes'][s['route_key']], s['pheromone_sha256'])
                    for s in record['trace']]
        assert all(len(r['trace']) == 48 and not r['algorithm_error'] for r in records.values())
        for arm in (C, A):
            baseline = last.trajectory(*args, arm, ref, old, fixed=48)
            assert raw(records[arm]) == raw(baseline) and records[arm]['routes'] == baseline['routes']
            assert [(x['iteration'], x['pair'], x['accepted']) for x in records[arm]['repairs']] == [
                (x['iteration'], x['pair'], x['accepted']) for x in baseline['repairs']]
        assert raw(records[QUALITY]) == raw(records[C])
        assert any(r['step'] == 2 and r['accepted'] for r in records[QUALITY]['repairs'])
        for arm in ARMS:
            verify_repairs(records[arm], plan['arms'][arm]['repair_steps'], plan, timed=False)
        distances = runner.distances(coords)
        raw_h = np.asarray(score(distances.copy()), dtype=float)
        ranked = distances.copy()
        np.fill_diagonal(ranked, np.inf)
        near = np.argsort(ranked, axis=1, kind='stable')[:, :plan['neighbors']]
        far = np.ones_like(distances, dtype=bool)
        far[np.arange(len(near))[:, None], near] = False
        raw_h[far] *= .25
        expected = np.maximum(raw_h, 1e-9).astype(np.float32)
        np.fill_diagonal(expected, 1.)
        speed_settings = plan['arms'][SPEED]
        below = base.build_heuristic(distances, score, 'B',
                                     {**plan, 'far_multiplier': speed_settings['far_multiplier']}).numpy()
        assert np.array_equal(below, expected)
        events = [{'seconds': 1.98, 'objective': 14, 'route_key': '1:raw', 'source': 'raw'},
                  {'seconds': 1.99, 'objective': 12, 'route_key': '1:repair', 'source': 'repair'},
                  {'seconds': 2.01, 'objective': 10, 'route_key': '1:repair2', 'source': 'repair'}]
        result = prior.score_events(events, [], {'baseline': 20, 'target': 11})
        assert result['snapshots']['2s'] == events[1] and result['hit_event'] == events[2]
        write(checks, {'fixed_iterations': 48, 'frozen_controls_match': True,
                       'double_preserves_raw_and_pheromone': True, 'second_step_input_verified': True,
                       'strong_near_matrix_verified': True, 'separate_step_timing_verified': True})
    measure(folder, smoke, first, archive, models, solve, aco, plan)
    complete = folder / 'raw' / frozen.block_path(smoke, first['seed'])
    marker = folder / 'paused.json'
    if not marker.exists():
        try:
            measure(folder, smoke, second, archive, models, solve, aco, plan, test_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(complete)})
            raise
        raise AssertionError('Expected interrupted smoke block')
    resumed = measure(folder, smoke, second, archive, models, solve, aco, plan)
    partials = [r for p in (folder / 'attempts').glob('*.json')
                if (r := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(partials) == len(partials[0]['records']) == 1 and resumed['attempt'] > partials[0]['attempt']
    assert read(marker)['first_sha256'] == sha(complete) and resumed['order'] == partials[0]['order']
    write(final, {'protocol_sha256': sha(PLAN), 'rule_checks_sha256': sha(checks),
                  'completed_block_sha256': sha(complete), 'replacement_attempt': resumed['attempt']})
    print('Acceptance complete: controls, two-step lineage, weights, deadlines and resume.', flush=True)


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
                    print(f'Mechanism screen: {count}/{TOTAL} paired blocks', flush=True)
    assert len(blocks) == len(list((folder / 'raw').glob('*.json'))) == TOTAL
    return blocks


def stats(blocks, plan):
    folder = OUT / 'screen'
    batch_by_map = {c['id']: name for name in ('batch1', 'batch2') for c in plan['maps'][name]}
    rows = []
    for b in blocks:
        for arm in ARMS:
            record = b['records'][arm]
            if not record['algorithm_error']:
                verify_repairs(record, plan['arms'][arm]['repair_steps'], plan, timed=True)
            row = frozen.row_metrics(b, arm)
            assert row['cpu_busy'] <= plan['cpu_limit']
            hit = record['hit_event'] or {}
            rows.append({'batch': batch_by_map[row['map']], **row, 'hit_iteration': hit.get('iteration'),
                         'hit_on_step2': int(hit.get('route_key', '').endswith(':repair2')),
                         'step2_count': sum(r['step'] == 2 for r in record['repairs']),
                         'step2_seconds': sum(r['duration'] for r in record['repairs'] if r['step'] == 2)})
    keys = {(r['map'], r['seed'], r['arm']): r for r in rows}
    assert len(keys) == len(rows) == 128
    cols = (*frozen.CORE, *frozen.COSTS, 'step2_count', 'step2_seconds', 'hit_on_step2')
    maps = []
    for batch in ('batch1', 'batch2'):
        for case in plan['maps'][batch]:
            for arm in ARMS:
                group = [keys[(case['id'], b['seed'], arm)] for b in case['blocks']]
                maps.append({'batch': batch, 'map': case['id'], 'dist': case['dist'], 'arm': arm,
                             **last.previous.averages(group, cols), 'failures': sum(r['failure'] for r in group),
                             'hits': sum(r['H'] for r in group)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', maps)
    scores = {}
    for batch in ('batch1', 'batch2', 'pooled'):
        subset = [r for r in maps if batch == 'pooled' or r['batch'] == batch]
        grouped = {arm: [r for r in subset if r['arm'] == arm] for arm in ARMS}
        overall = {arm: {**last.previous.averages(g, cols), 'failures': sum(r['failures'] for r in g),
                         'hits': sum(r['hits'] for r in g)} for arm, g in grouped.items()}
        for arm in ARMS:
            its = [r['hit_iteration'] for r in rows if r['arm'] == arm and r['hit_iteration'] is not None
                   and (batch == 'pooled' or r['batch'] == batch)]
            overall[arm]['hit_iteration_when_hit'] = float(np.mean(its)) if its else None
        cases = plan['maps']['batch1']+plan['maps']['batch2'] if batch == 'pooled' else plan['maps'][batch]
        draws = base.bootstrap(cases, plan)
        v = {arm: {k: np.array([r[k] for r in g], dtype=float) for k in ('Q', 'T', 'F', 'H')}
             for arm, g in grouped.items()}
        versus, hit_iteration = {}, {}
        for arm, x in v.items():
            versus[arm], hit_iteration[arm] = {}, {}
            for ref in (C, A):
                y = v[ref]
                versus[arm][ref] = {'G2_pp': runner.stats(y['Q']-x['Q'], draws),
                                    'T_ratio': runner.stats(x['T'], draws, y['T']),
                                    'G_final_pp': runner.stats(y['F']-x['F'], draws),
                                    'H_delta_pp': runner.stats(100*(x['H']-y['H']), draws)}
                pair = [(keys[(case['id'], b['seed'], arm)]['hit_iteration'],
                         keys[(case['id'], b['seed'], ref)]['hit_iteration'])
                        for case in cases for b in case['blocks']]
                pair = [(a, b) for a, b in pair if a is not None and b is not None]
                hit_iteration[arm][ref] = {'both_hit': len(pair),
                    'delta_iterations': float(np.mean([a-b for a, b in pair])) if pair else None}
        archive = [Evaluation(a, r['Q'], r['T']) for a, r in overall.items()
                   if r['Q'] is not None and r['F'] is not None and not r['failures']]
        scores[batch] = {'overall': overall, 'comparisons': versus, 'point_frontier': freeze(archive)['front'],
                         'hit_iteration_both_hit': hit_iteration}
    invalid = Counter(reason for path in (folder / 'attempts').glob('*.json')
                      if (reason := read(path)['row']['reason']) is not None)
    return scores, dict(invalid)


def decision(scores, rounds, plan):
    limits = plan['thresholds']
    def get(batch, arm, ref, metric):
        data = scores[batch]['comparisons'][arm][ref][metric]
        return data['estimate'] if data else math.nan
    checks = {}
    for arm in NEW:
        q = get('pooled', arm, C, 'G2_pp')
        quality = q >= limits['quality_pp'] and get('pooled', arm, C, 'T_ratio') <= limits['quality_time_cap']
        speed = get('pooled', arm, A, 'T_ratio') <= limits['speed_ratio'] and q >= -limits['speed_quality_loss_pp']
        guard = (get('pooled', arm, C, 'G_final_pp') >= -limits['last_loss_pp'] and
                 get('pooled', arm, C, 'H_delta_pp') >= -limits['hit_loss_pp'])
        frontier = {b: arm in scores[b]['point_frontier'] for b in rounds}
        pareto = {b: arm in steps[-1]['pareto_only'] for b, steps in rounds.items()}
        q_dir = all(get(b, arm, C, 'G2_pp') > 0 for b in rounds)
        t_dir = all(get(b, arm, A, 'T_ratio') < 1 for b in rounds)
        pooled = scores['pooled']['overall']
        complete = all(not pooled[a]['failures'] and pooled[a]['Q'] is not None and pooled[a]['F'] is not None
                       for a in (arm, A, C))
        checks[arm] = {'valid': complete, 'quality_amplitude': quality, 'speed_amplitude': speed, 'guards': guard,
                       'frontier_by_batch': frontier, 'pareto_only_by_batch': pareto, 'quality_direction_both': q_dir,
                       'speed_direction_both': t_dir, 'promoted': complete and guard and all(frontier.values())
                       and all(pareto.values()) and ((quality and q_dir) or (speed and t_dir))}
    promoted = [a for a, flags in checks.items() if flags['promoted']]
    return {'promoted': bool(promoted), 'candidates': promoted, 'by_candidate': checks}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Mechanism screen already completed.', flush=True)
        return 0
    before = time.perf_counter()
    previous = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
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
        rounds = last.previous.replay(scores, plan)
        gate = decision(scores, rounds, plan)
        write(OUT / 'parent_replay.json', rounds)
        write(OUT / 'screen_decision.json', gate)
        write(OUT / 'summary.json', {'protocol_sha256': sha(PLAN), 'scores': scores, 'decision': gate,
                                     'invalid_attempts': invalid, 'maps': 16, 'blocks': TOTAL, 'measurements': 128,
                                     'api_calls': 0, 'session_seconds': previous+time.perf_counter()-before})
        write(status, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'api_calls': 0})
        print(f'Mechanism screen complete. Promoted: {gate["promoted"]}', flush=True)
        return 0
    except InterruptedError as exc:
        p = read(status) if status.exists() else {'blocks': 0, 'total': TOTAL}
        write(status, {**p, 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
        return 75 if str(exc) == 'acceptance_pause' else 0
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-before})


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
