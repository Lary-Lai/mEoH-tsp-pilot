"""Confirm the frozen 408 candidate against the two-step repair reference."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_repair_equal_budget_pilot as pilot
import numpy as np
import torch

base, runner = pilot.base, pilot.runner
read, write, sha = pilot.read, pilot.write, pilot.sha
save_block, load_block = pilot.save_block, pilot.load_block
OUT = pilot.OUT.parent / '20261204_候选408独立速度复验'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_复验408与独有候选定向搜索_20261204.txt')
REF, NEW = 'double_repair', '408e16076f'
ARMS = (REF, NEW)
FROZEN_ID = '408e16076f239face31a1d47730367e345a6a87a486d4714d49104688478d3d2'
TOTAL = 128


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    preceding = read(pilot.PLAN)
    base.timing.verify(preceding)
    assert read(pilot.OUT / 'state.json')['status'] == 'completed'
    previous = read(pilot.OUT / 'summary.json')
    assert FROZEN_ID in previous['pareto_exclusive_nominees']
    frozen_path = pilot.OUT / 'frozen_nominees.json'
    frozen = read(frozen_path)
    assert frozen['protocol_sha256'] == sha(pilot.PLAN)
    assert frozen['development_sha256'] == sha(pilot.OUT / 'development_summary.json')
    selected = frozen['nominees']['pair3']['PARETO']
    assert selected['id'] == pilot.identifier(selected['spec']) == FROZEN_ID
    ref_id = preceding['controls'][pilot.START]
    reference = preceding['configs'][ref_id]
    assert ref_id == pilot.identifier(reference)
    for x in (selected['spec'], reference):
        assert x['near'] is True and x['neighbors'] == 12 and x['far_multiplier'] == .5
        assert x['repair_steps'] == 2 and x['pairs_per_repair'] == 256
    assert tuple(selected['spec'][k] for k in pilot.PARAMS) == (.332935, 1.389875, .7, 8)
    split = base.timing.datasets(DATA, {'408_smoke': 1, '408_confirmation': 8}, 8426120400)
    cases, smoke = split['408_confirmation'], split['408_smoke']
    with np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 36
    history = set(Path(p).resolve() for p in preceding['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    arr = archive[name]
                except ValueError:
                    continue
                if arr.shape[-2:] == (400, 2) and arr.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in arr.reshape(-1, 400, 2)), path
    seed = 1936120401
    rng = random.Random(seed)
    rng.shuffle(cases)
    for i, case in enumerate(cases+smoke):
        case['coordinate_seed'] = case.pop('seed')+3000000000
        case['coordinate_sha256'] = hashes[case['id']]
        orders = [list(ARMS), list(ARMS), list(reversed(ARMS)), list(reversed(ARMS))]
        rng.shuffle(orders)
        case['blocks'] = [{'seed': 1936120500+4*i+j, 'order': order} for j,order in enumerate(orders)]
    assert Counter(c['dist'] for c in cases) == dict.fromkeys(base.DIST, 8)
    locked = [Path(__file__), DESIGN, DATA, pilot.PLAN, frozen_path, pilot.OUT/'summary.json',
              pilot.OUT/'development_summary.json']
    carry = ('ants', 'directed_neighbors', 'accept_epsilon', 'deadlines', 'baseline_iterations',
             'target_iterations', 'target_seed_offset', 'cpu_limit', 'attempt_limit', 'references')
    plan = {k: preceding[k] for k in carry}
    plan.update(files={**preceding['files'], **{str(p): sha(p) for p in locked}}, cases=cases, smoke=smoke,
                specs={REF: reference, NEW: selected['spec']}, config_ids={REF: ref_id, NEW: FROZEN_ID},
                deduplicated_against=list(map(str, sorted(history))), order_seed=seed,
                bootstrap_seed=1936120491, bootstrap_draws=20000, one_sided_tail=.05/4,
                speed_ratio=.9, quality_loss_limit=.25, final_loss_limit=.25, hit_delta_limit_pp=-5.,
                torch_threads=1, api_calls=0)
    write(PLAN, plan)
    return plan


def pause_reason():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def measure(folder, archive, case, block, models, solve, aco, plan, inject_pause=False):
    points, seed, order = archive[case['id']], block['seed'], block['order']
    assert base.fingerprint(points) == case['coordinate_sha256']
    tag = pilot.frozen.frozen.identity(case, seed, sha(PLAN))
    name = pilot.frozen.frozen.block_path(case, seed)
    ref_path = folder / 'references' / name
    if ref_path.exists():
        ref = load_block(ref_path, tag)
    else:
        if reason := pause_reason():
            raise InterruptedError(reason)
        b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        goal = solve(points, seed+plan['target_seed_offset'], models['SO_05'], aco,
                     max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'], 'target': goal['trace'][-1]['objective']}
        assert all(math.isfinite(ref[k]) and ref[k] > 0 for k in ('baseline', 'target'))
        save_block(ref_path, ref)
    tag = {**tag, 'reference_sha256': sha(ref_path)}
    final = folder / 'raw' / name
    if final.exists():
        r = load_block(final, tag)
        assert r['reason'] is None and r['order'] == order and set(r['records']) == set(ARMS)
        return r
    for attempt in range(plan['attempt_limit']):
        if reason := pause_reason():
            raise InterruptedError(reason)
        path = folder / 'attempts' / f'{Path(name).stem}_{attempt:02}.json'
        if path.exists():
            result = load_block(path, tag)
            if result['reason'] is None:
                break
            continue
        result = {'identity': tag, 'reference': ref, 'order': order, 'attempt': attempt,
                  'reason': 'incomplete', 'records': {}}
        save_block(path, result)
        for arm in order:
            if reason := pause_reason():
                result['reason'] = reason
                break
            before = base.monitor.ticks()
            data = pilot.trajectory(points, seed, plan['specs'][arm], aco, ref, plan)
            after = base.monitor.ticks()
            cpu = 1-(after[0]-before[0])/max(1, after[1]-before[1])
            result['records'][arm] = {**data, 'cpu_busy': cpu}
            reason = pause_reason()
            if reason or cpu > plan['cpu_limit'] or inject_pause:
                result['reason'] = reason or ('system_cpu' if cpu > plan['cpu_limit'] else 'acceptance_pause')
                break
            save_block(path, result)
        if result['reason'] == 'incomplete':
            result['reason'] = None
        save_block(path, result)
        if result['reason'] is None:
            break
        if result['reason'] != 'system_cpu':
            raise InterruptedError(result['reason'])
        print(f'{folder.name} {Path(name).stem}: CPU retry {attempt+1}', flush=True)
        time.sleep(2)
    else:
        raise RuntimeError(f'Attempt budget exhausted for {name}')
    assert result['order'] == order and set(result['records']) == set(ARMS)
    save_block(final, result)
    return result


def validate(archive, models, solve, aco, plan):
    folder = OUT / 'acceptance'
    pilot.frozen.prior.prior.folders(folder)
    path = folder / 'verified.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    smoke = plan['smoke'][0]
    first, second = smoke['blocks'][:2]
    report = folder / 'checks.json'
    if not report.exists():
        point, seed = archive[smoke['id']], first['seed']
        ref = {'baseline': 1., 'target': 0.}
        for arm, spec in plan['specs'].items():
            assert pilot.identifier(spec) == plan['config_ids'][arm]
            engine = base.previous.engine
            params = {**{k: spec[k] for k in pilot.PARAMS}, 'style': 'adaptive_distance',
                      'rank_blend': 0., 'far_floor': 0.}
            arm_plan = {**plan, 'neighbors': 12, 'pairs_per_repair': 256, 'arms': {
                arm: {'near': True, 'far_multiplier': .5, 'repair_steps': 2}}}
            expected = pilot.frozen.trajectory(point, seed, lambda dist: engine.score(params, dist),
                                              aco, arm, ref, arm_plan, fixed=48)
            actual = pilot.trajectory(point, seed, spec, aco, ref, plan, fixed=48)
            def raw(r):
                return [(x['objective'],x['pheromone_sha256'],r['routes'][x['route_key']]) for x in r['trace']]
            assert len(actual['trace']) == 48 and not actual['algorithm_error']
            assert raw(actual) == raw(expected) and actual['routes'] == expected['routes']
            pilot.frozen.verify_repairs(actual, 2, arm_plan, timed=False)
        e = [{'seconds': 1.99, 'objective': 12, 'source': 'repair', 'route_key': '1:repair'},
             {'seconds': 2.01, 'objective': 10, 'source': 'repair', 'route_key': '1:repair2'}]
        checked = pilot.frozen.prior.score_events(e, [], {'baseline': 20., 'target': 11.})
        assert checked['snapshots']['2s'] == e[0] and checked['hit_event'] == e[1]
        write(report, {'fixed_iterations': 48, 'config_hashes_verified': True, 'timing_boundary_verified': True})
    measure(folder, archive, smoke, first, models, solve, aco, plan)
    first_path = folder / 'raw' / pilot.frozen.frozen.block_path(smoke, first['seed'])
    marker = folder / 'pause_test.json'
    if not marker.exists():
        try:
            measure(folder, archive, smoke, second, models, solve, aco, plan, inject_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(first_path)})
            raise
        raise AssertionError('Expected checkpoint interruption')
    recovered = measure(folder, archive, smoke, second, models, solve, aco, plan)
    partial = [r for p in (folder / 'attempts').glob('*.json')
               if (r := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(partial) == len(partial[0]['records']) == 1
    assert recovered['attempt'] > partial[0]['attempt'] and recovered['order'] == partial[0]['order']
    assert read(marker)['first_sha256'] == sha(first_path)
    write(path, {'protocol_sha256': sha(PLAN), 'checks_sha256': sha(report), 'restored': True})
    print('Acceptance complete: candidate hashes, 48 native iterations, cutoffs and resume.', flush=True)


def collect(archive, models, solve, aco, plan):
    path = OUT / 'confirmation'
    pilot.frozen.prior.prior.folders(path)
    results = []
    for case in plan['cases']:
        for block in case['blocks']:
            results.append(measure(path, archive, case, block, models, solve, aco, plan))
            count = len(results)
            write(OUT / 'state.json', {'status': 'running', 'blocks': count, 'total': TOTAL, 'api_calls': 0})
            if count == 1 or count % 16 == 0:
                print(f'408 confirmation: {count}/{TOTAL} paired blocks', flush=True)
    assert len(results) == len(list((path/'raw').glob('*.json'))) == TOTAL
    return results


def summarize(blocks, plan):
    path = OUT / 'confirmation'
    rows = []
    for block in blocks:
        for arm in ARMS:
            rec = block['records'][arm]
            if not rec['algorithm_error']:
                pilot.frozen.verify_repairs(rec, 2, {**plan, 'pairs_per_repair': 256}, timed=True)
            row = pilot.frozen.frozen.row_metrics(block, arm)
            assert row['cpu_busy'] <= plan['cpu_limit']
            hit = rec['hit_event'] or {}
            rows.append({**row, 'hit_iteration': hit.get('iteration'),
                         'hit_on_step2': int(hit.get('route_key', '').endswith(':repair2'))})
    key = {(r['map'],r['seed'],r['arm']): r for r in rows}
    assert len(key) == len(rows) == 256
    cols = (*pilot.frozen.frozen.CORE, *pilot.frozen.frozen.COSTS, 'hit_on_step2')
    avg = pilot.frozen.last.previous.averages
    maps = []
    for case in plan['cases']:
        for arm in ARMS:
            own = [key[case['id'], b['seed'], arm] for b in case['blocks']]
            maps.append({'map': case['id'], 'dist': case['dist'], 'arm': arm, **avg(own, cols),
                         'hits': sum(r['H'] for r in own), 'failures': sum(r['failure'] for r in own)})
    runner.csv_atomic(path/'per_seed.csv', rows)
    runner.csv_atomic(path/'per_map.csv', maps)
    def describe(cases, draw, tail):
        selected = {c['id'] for c in cases}
        selected_rows = {arm: [r for r in maps if r['map'] in selected and r['arm']==arm] for arm in ARMS}
        overall = {arm: {**avg(own, cols), 'hits': sum(r['hits'] for r in own),
                         'failures': sum(r['failures'] for r in own)} for arm,own in selected_rows.items()}
        def matrix(arm, field):
            return np.array([r[field] for r in selected_rows[arm]], dtype=float)
        results = {'R': runner.stats(matrix(NEW,'T'), draw, matrix(REF,'T'), tail),
                   'Q_loss': runner.stats(matrix(NEW,'Q')-matrix(REF,'Q'), draw, tail=tail),
                   'F_loss': runner.stats(matrix(NEW,'F')-matrix(REF,'F'), draw, tail=tail),
                   'H_delta': runner.stats(100*(matrix(NEW,'H')-matrix(REF,'H')), draw, tail=tail)}
        pair = [(key[c['id'], b['seed'], NEW]['hit_iteration'], key[c['id'], b['seed'], REF]['hit_iteration'])
                for c in cases for b in c['blocks']]
        return {'overall': overall, 'metrics': results,
                'paired_hits': dict(Counter(
                    'both' if a is not None and b is not None else '408_only' if a is not None else
                    'reference_only' if b is not None else 'neither' for a,b in pair)),
                'hit_iteration_diff_when_both': (
                    float(np.mean([a-b for a,b in pair if a is not None and b is not None]))
                    if any(a is not None and b is not None for a,b in pair) else None)}
    cases = plan['cases']
    pooled = describe(cases, base.bootstrap(cases, plan), plan['one_sided_tail'])
    by_dist = {}
    rng = np.random.default_rng(plan['bootstrap_seed'])
    for dist in base.DIST:
        part = [c for c in cases if c['dist'] == dist]
        draws = rng.integers(len(part), size=(plan['bootstrap_draws'],len(part)))
        by_dist[dist] = describe(part, draws, .025)
    m = pooled['metrics']
    checks = {'complete': all(not r['failures'] for r in pooled['overall'].values()) and
                          all(x is not None for x in m.values()),
              'speed_direction': bool(m['R'] and m['R']['adjusted_upper'] < 1),
              'speed_point_10pct': bool(m['R'] and m['R']['estimate'] <= plan['speed_ratio']),
              'speed_bound_10pct': bool(m['R'] and m['R']['adjusted_upper'] <= plan['speed_ratio'])}
    for name, rule in (('Q_loss','quality_loss_limit'),('F_loss','final_loss_limit')):
        r = m[name]
        checks[name] = bool(r and max(r['estimate'], r['adjusted_upper']) <= plan[rule])
    h = m['H_delta']
    checks['H_delta'] = bool(h and min(h['estimate'],h['adjusted_lower']) >= plan['hit_delta_limit_pp'])
    checks['practical_speed_confirmed'] = all(checks[k] for k in
        ('complete','speed_direction','speed_point_10pct','Q_loss','F_loss','H_delta'))
    invalid = Counter(reason for p in (path/'attempts').glob('*.json')
                      if (reason := read(p)['row']['reason']) is not None)
    return {'pooled': pooled, 'by_distribution': by_dist, 'checks': checks, 'invalid_attempts': dict(invalid)}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    state = OUT / 'state.json'
    if state.exists() and read(state)['status'] == 'completed':
        print('408 confirmation already completed.', flush=True)
        return 0
    started = time.perf_counter()
    earlier = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            validate(archive, models, solve, aco, plan)
            blocks = collect(archive, models, solve, aco, plan)
        summary = summarize(blocks, plan)
        write(OUT/'summary.json', {**summary, 'protocol_sha256': sha(PLAN), 'maps': 32, 'blocks': len(blocks),
                                  'measurements': 2*len(blocks), 'api_calls': 0,
                                  'session_seconds': earlier+time.perf_counter()-started})
        write(state, {'status': 'completed', 'blocks': len(blocks), 'total': TOTAL, 'api_calls': 0})
        print(f'408 confirmation complete. Practical speed: {summary["checks"]["practical_speed_confirmed"]}', flush=True)
        return 0
    except InterruptedError as exc:
        current = read(state) if state.exists() else {'blocks': 0, 'total': TOTAL}
        write(state, {**current, 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
        return 75 if str(exc) == 'acceptance_pause' else 0
    finally:
        write(OUT/f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            sys.exit(run(args.resume))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
