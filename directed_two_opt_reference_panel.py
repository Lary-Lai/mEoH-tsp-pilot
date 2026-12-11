"""Zero-API, paired TSP400 reference panel and two-factor repair ablation."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import directed_two_opt_confirmation as confirmed
import numpy as np
import torch

frozen, base, runner, prior = confirmed.frozen, confirmed.base, confirmed.runner, confirmed.prior
read, write, sha = frozen.read, frozen.write, frozen.sha
save_block, load_block = frozen.save_block, frozen.load_block
OUT = confirmed.OUT.parent / '20261203_改进C强参照同场对照'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_改进C强参照定位与双目标搜索公平对照_20261203.txt')
A_REPAIR, C = 'A_directed', frozen.C
ARMS = ('A', 'B', A_REPAIR, C, 'TUNE_1_11', 'TUNE_3_09', 'C3_MEOH_15', 'SO_05')
TOTAL = 48


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(confirmed.PLAN)
    base.timing.verify(old)
    assert read(confirmed.OUT / 'state.json')['status'] == 'completed'
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    parts = base.timing.datasets(DATA, {'panel_smoke': 1, 'panel': 6}, 7826120300)
    cases, smoke = parts['panel'], parts['panel_smoke']
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {name: base.fingerprint(archive[name]) for name in archive.files}
    new_hashes = set(fingerprints.values())
    assert len(new_hashes) == 28
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    array = archive[name]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in new_hashes for p in array.reshape(-1, 400, 2)), path
    seed = 1876120301
    rng = random.Random(seed)
    labels = list(ARMS)
    rng.shuffle(labels)
    pattern = (0, 1, 7, 2, 6, 3, 5, 4)
    orders = [[labels[(shift+i)%8] for i in pattern] for shift in range(8)]
    rng.shuffle(orders)
    for i, dist in enumerate(base.DIST):
        maps = [case for case in cases if case['dist'] == dist]
        assert len(maps) == 6
        assigned = orders + orders[(i%2)*4:(i%2+1)*4]
        rng.shuffle(assigned)
        for j, case in enumerate(maps):
            case['blocks'] = [{'seed': 1876120400+24*i+2*j+k, 'order': assigned[2*j+k]} for k in range(2)]
        dist_counts = Counter((arm, i) for order in assigned for i, arm in enumerate(order))
        assert set(dist_counts.values()) == {1, 2}
    global_counts = Counter((arm, i) for case in cases for block in case['blocks']
                            for i, arm in enumerate(block['order']))
    assert len(global_counts) == 64 and set(global_counts.values()) == {6}
    for i, case in enumerate(smoke):
        case['blocks'] = [{'seed': 1876120900+i*10+j, 'order': orders[j]} for j in range(2)]
    for case in [*cases, *smoke]:
        case['coordinate_seed'] = case.pop('seed') + 3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
    rng.shuffle(cases)
    references = {**old['references'], **{cid: str(base.previous.source(cid)) for cid in ARMS[4:]}}
    settings = {arm: {'model': base.REFERENCE if arm in ARMS[:4] else arm,
                      'near': arm in ('B', C), 'repair': arm in (A_REPAIR, C)} for arm in ARMS}
    locked = [Path(__file__), DESIGN, confirmed.PLAN, DATA, *map(Path, references.values())]
    for model_path in map(Path, references.values()):
        if str(model_path) in old['files']:
            assert sha(model_path) == old['files'][str(model_path)]
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'references': references, 'arms': settings, 'maps': {'panel': cases, 'smoke': smoke},
            'source_protocol_sha256': sha(confirmed.PLAN), 'order_seed': seed, 'api_calls': 0,
            'bootstrap_seed': 1876120333, 'bootstrap_draws': 20000,
            'deduplicated_against': [str(p) for p in sorted(history)], 'seeds_per_map': 2,
            'metrics': 'Mean 2s normalized gap and mean time to SO_05@60 with capped misses. Descriptive screening.',
            'thresholds': {'last_gap_loss_pp': .25, 'hit_rate_loss_pp': 5.}}
    write(PLAN, plan)
    return plan


def trajectory(points, seed, score, aco, settings, ref, plan, fixed=None):
    """Use the same event logic and repair routine for all eight configurations."""
    runner.seed_all(seed)
    started = time.perf_counter()
    distances = runner.distances(points)
    ds32 = distances.astype(np.float32)
    h = base.build_heuristic(distances, score, 'B' if settings['near'] else 'A', plan)
    solver = aco(ds32, h, n_ants=plan['ants'])
    nearest, prep_seconds = None, 0.
    if settings['repair']:
        before = time.perf_counter()
        nearest = frozen.neighbor_table(ds32, plan['directed_neighbors'])
        prep_seconds = time.perf_counter()-before
    trace, events, repairs, routes = [], [], [], {}
    raw_best = published = math.inf
    elapsed, error = time.perf_counter()-started, None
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
        if settings['repair'] and new:
            repair_started = time.perf_counter()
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
            'neighbor_table_seconds': prep_seconds, 'algorithm_error': error,
            **prior.score_events(events, trace, ref)}


def pause_reason():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def measure(folder, case, block, archive, models, solve, aco, plan, test_pause=False):
    points = archive[case['id']]
    assert base.fingerprint(points) == case['coordinate_sha256']
    seed, order = block['seed'], block['order']
    tag = frozen.identity(case, seed, sha(PLAN))
    name = frozen.block_path(case, seed)
    ref_path = folder / 'references' / name
    if ref_path.exists():
        ref = load_block(ref_path, tag)
    else:
        if reason := pause_reason():
            raise InterruptedError(reason)
        b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        goal = solve(points, seed+plan['target_seed_offset'], models['SO_05'], aco,
                     max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'],
               'target': goal['trace'][-1]['objective'], 'target_seed': seed+plan['target_seed_offset']}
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
            settings = plan['arms'][arm]
            start_ticks = base.monitor.ticks()
            result = trajectory(points, seed, models[settings['model']], aco, settings, ref, plan)
            end_ticks = base.monitor.ticks()
            busy = 1-(end_ticks[0]-start_ticks[0])/max(1, end_ticks[1]-start_ticks[1])
            row['records'][arm] = {**result, 'cpu_busy': busy}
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


def validate(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    prior.prior.folders(folder)
    verified = folder / 'verified.json'
    if verified.exists():
        assert read(verified)['protocol_sha256'] == sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    first, second = case['blocks']
    checks = folder / 'rule_checks.json'
    if not checks.exists():
        points, ref = archive[case['id']], {'target': 0, 'baseline': 1}
        seed = first['seed']
        def run_arm(arm):
            settings = plan['arms'][arm]
            return trajectory(points, seed, models[settings['model']], aco, settings, ref, plan, fixed=48)
        def raw(rec):
            return [(t['objective'], rec['routes'][t['route_key']], t['pheromone_sha256']) for t in rec['trace']]
        records = {arm: run_arm(arm) for arm in ARMS}
        assert all(len(r['trace']) == 48 and not r['algorithm_error'] for r in records.values())
        for arm in ('A', 'B', C, *ARMS[4:]):
            mode = arm if arm in ('A', 'B', C) else 'A'
            model = plan['arms'][arm]['model']
            old = frozen.trajectory(points, seed, models[model], aco, mode, ref, plan, fixed=48)
            assert raw(records[arm]) == raw(old)
            assert records[arm]['routes'] == old['routes']
            assert [r['pair'] for r in records[arm]['repairs']] == [r['pair'] for r in old['repairs']]
        for plain, fixed in (('A', A_REPAIR), ('B', C)):
            assert raw(records[plain]) == raw(records[fixed])
            assert records[fixed]['repairs'] and all(r['evaluated'] == 256 for r in records[fixed]['repairs'])
        events = [{'seconds': 1.99, 'objective': 12, 'source': 'raw'},
                  {'seconds': 2.01, 'objective': 9, 'source': 'repair'},
                  {'seconds': frozen.CAP+.01, 'objective': 7, 'source': 'repair'}]
        for target, hit, sec in ((13, True, 1.99), (10, True, 2.01), (8, False, frozen.CAP)):
            got = prior.score_events(events, [], {'target': target, 'baseline': 20})
            assert (got['hit'], got['hit_seconds']) == (hit, sec)
            assert got['snapshots']['2s'] == events[0] and got['snapshots']['5.09s'] == events[1]
        write(checks, {'fixed_iterations': 48, 'archived_rule_matches': list(ARMS[:2]+ARMS[3:]),
                       'repair_does_not_change_raw_or_pheromone': True, 'event_cutoffs_verified': True})
    measure(folder, case, first, archive, models, solve, aco, plan)
    first_file = folder / 'raw' / frozen.block_path(case, first['seed'])
    marker = folder / 'paused.json'
    if not marker.exists():
        try:
            measure(folder, case, second, archive, models, solve, aco, plan, test_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(first_file)})
            raise
        raise AssertionError('Expected interrupted smoke block')
    resumed = measure(folder, case, second, archive, models, solve, aco, plan)
    partials = [row for p in (folder / 'attempts').glob('*.json')
                if (row := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(partials) == len(partials[0]['records']) == 1
    assert resumed['attempt'] > partials[0]['attempt'] and resumed['order'] == partials[0]['order']
    assert read(marker)['first_sha256'] == sha(first_file)
    write(verified, {'protocol_sha256': sha(PLAN), 'rule_checks_sha256': sha(checks),
                     'completed_block_sha256': sha(first_file), 'replacement_attempt': resumed['attempt']})
    print('Acceptance passed: fixed trajectories, repair events, cutoffs and resume.', flush=True)


def collect(archive, models, solve, aco, plan):
    folder = OUT / 'panel'
    prior.prior.folders(folder)
    blocks = []
    for case in plan['maps']['panel']:
        for block in case['blocks']:
            blocks.append(measure(folder, case, block, archive, models, solve, aco, plan))
            count = len(blocks)
            write(OUT / 'state.json', {'status': 'running', 'blocks': count, 'total': TOTAL, 'api_calls': 0})
            if count == 1 or count % 8 == 0:
                print(f'Reference panel: {count}/{TOTAL} complete blocks', flush=True)
    assert len(blocks) == len(list((folder / 'raw').glob('*.json'))) == TOTAL
    return blocks


def stats(blocks, plan):
    folder = OUT / 'panel'
    cases = plan['maps']['panel']
    rows = [frozen.row_metrics(block, arm) for block in blocks for arm in ARMS]
    assert all(row['cpu_busy'] <= plan['cpu_limit'] for row in rows)
    keyed = {(r['map'], r['seed'], r['arm']): r for r in rows}
    assert len(keyed) == len(rows) == 384
    columns = (*frozen.CORE, *frozen.COSTS)
    maps = []
    for case in cases:
        for arm in ARMS:
            group = [keyed[(case['id'], b['seed'], arm)] for b in case['blocks']]
            maps.append({'map': case['id'], 'dist': case['dist'], 'arm': arm,
                         **{k: float(np.mean([r[k] for r in group])) if all(r[k] is not None for r in group) else None
                            for k in columns}, 'failures': sum(r['failure'] for r in group)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', maps)
    vectors = {arm: {k: np.array([r[k] for r in maps if r['arm'] == arm], dtype=float) for k in columns}
               for arm in ARMS}
    def mean(x):
        return float(x.mean()) if np.isfinite(x).all() else None
    overall = {arm: {**{k: mean(v) for k, v in vectors[arm].items()},
                     'hits': sum(r['H'] for r in rows if r['arm'] == arm),
                     'failures': sum(r['failure'] for r in rows if r['arm'] == arm),
                     'first_hit_from_repair': sum(r['arm'] == arm and r['hit_source'] == 'repair' for r in rows)}
               for arm in ARMS}
    draws = base.bootstrap(cases, plan)
    def compare(new, original):
        a, b = vectors[new], vectors[original]
        return {'G2_pp': runner.stats(b['Q']-a['Q'], draws),
                'T_ratio': runner.stats(a['T'], draws, b['T']),
                'G_final_pp': runner.stats(b['F']-a['F'], draws),
                'hit_delta_pp': runner.stats(100*(a['H']-b['H']), draws),
                'direct_repair_pp': runner.stats(a['raw_Q']-a['Q'], draws),
                'construction_difference_pp': runner.stats(b['Q']-a['raw_Q'], draws)}
    c_vs = {arm: compare(C, arm) for arm in ARMS if arm != C}
    a_gain, b_gain = vectors['A']['Q']-vectors[A_REPAIR]['Q'], vectors['B']['Q']-vectors[C]['Q']
    time_arrays = [vectors[arm]['T'] for arm in ('A', A_REPAIR, 'B', C)]
    def interaction(mean_a, mean_a_repaired, mean_b, mean_b_repaired):
        return np.log(mean_b_repaired/mean_b)-np.log(mean_a_repaired/mean_a)
    time_interaction = float(interaction(*(a.mean() for a in time_arrays)))
    time_samples = interaction(*(a[draws].mean(axis=1) for a in time_arrays))
    effects = {'A_plus_repair_vs_A': compare(A_REPAIR, 'A'), 'C_vs_B': c_vs['B'],
               'G2_B_minus_A_pp': runner.stats(b_gain-a_gain, draws),
               'log_time_ratio_B_minus_A': {'estimate': time_interaction,
                                            'ci95': np.quantile(time_samples, [.025, .975]).tolist()}}
    eligible = {arm for arm, row in overall.items() if not row['failures'] and row['Q'] is not None and row['F'] is not None}
    def dominates(first, second):
        a, b = overall[first], overall[second]
        return a['Q'] <= b['Q'] and a['T'] <= b['T'] and (a['Q'] < b['Q'] or a['T'] < b['T'])
    dominated_by = {a: [b for b in ARMS if b in eligible and dominates(b, a)] for a in ARMS if a in eligible}
    frontier = [arm for arm, dominators in dominated_by.items() if not dominators]
    dist = {}
    for name in base.DIST:
        keep = [case['dist'] == name for case in cases]
        dist[name] = {a: {k: mean(v[keep]) for k, v in vectors[a].items() if k in ('Q','T','F','H')}
                      for a in ARMS}
    invalid = Counter(reason for path in (folder / 'attempts').glob('*.json')
                      if (reason := read(path)['row']['reason']) is not None)
    return {'maps': len(cases), 'blocks': len(blocks), 'measurements': len(rows), 'api_calls': 0,
            'overall': overall, 'C_vs_panel': c_vs, 'repair_effects': effects,
            'point_frontier': frontier, 'dominated_by': dominated_by, 'by_distribution': dist,
            'invalid_attempts': dict(invalid)}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Reference panel already completed.', flush=True)
        return 0
    started = time.perf_counter()
    earlier = sum(read(path)['seconds'] for path in OUT.glob('session_*.json'))
    previous = base.previous
    previous.engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(1)
    models = {cid: previous.engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            validate(archive, models, solve, aco, plan)
            blocks = collect(archive, models, solve, aco, plan)
        result = stats(blocks, plan)
        result['protocol_sha256'] = sha(PLAN)
        result['session_seconds'] = earlier+time.perf_counter()-started
        write(OUT / 'summary.json', result)
        write(status, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'api_calls': 0})
        print('Reference panel complete.', flush=True)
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
