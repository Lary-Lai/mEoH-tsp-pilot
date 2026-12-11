"""Independent paired confirmation of two-step repair and stronger near weighting."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_repair_construction_screen as frozen
from final_archive import Evaluation, freeze
import numpy as np
import torch

base, runner, prior = frozen.base, frozen.runner, frozen.prior
read, write, sha = frozen.read, frozen.write, frozen.sha
save_block, load_block = frozen.save_block, frozen.load_block
C, Q, S, A = frozen.ARMS
ARMS = frozen.ARMS
OUT = frozen.OUT.parent / '20261203_两次换边与加强近邻独立复验'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_两次换边与加强近邻独立复验_20261203.txt')
BATCHES = ('batch1', 'batch2')
TOTAL = 128
FAMILY = {
    'double_G2_vs_C': (Q, C, 'G2', 'lower'),
    'double_T_ratio_vs_C': (Q, C, 'T_ratio', 'upper'),
    'double_G2_vs_strong': (Q, S, 'G2', 'lower'),
    'strong_T_ratio_vs_double': (S, Q, 'T_ratio', 'upper'),
    'double_F_loss_vs_C': (Q, C, 'F_loss', 'upper'),
    'double_H_delta_vs_C': (Q, C, 'H_delta', 'lower'),
    'strong_F_loss_vs_C': (S, C, 'F_loss', 'upper'),
    'strong_H_delta_vs_C': (S, C, 'H_delta', 'lower'),
}


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(frozen.PLAN)
    base.timing.verify(old)
    assert read(frozen.OUT / 'state.json')['status'] == 'completed'
    assert old['arms'] == {
        C: {'near': True, 'far_multiplier': .5, 'repair_steps': 1},
        Q: {'near': True, 'far_multiplier': .5, 'repair_steps': 2},
        S: {'near': True, 'far_multiplier': .25, 'repair_steps': 1},
        A: {'near': False, 'far_multiplier': .5, 'repair_steps': 1},
    } and old['pairs_per_repair'] == 256
    parts = base.timing.datasets(DATA, {'confirm_smoke': 1, 'confirm1': 4, 'confirm2': 4}, 8226120300)
    batches = [parts['confirm1'], parts['confirm2']]
    smoke = parts['confirm_smoke']
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {name: base.fingerprint(archive[name]) for name in archive.files}
    new = set(fingerprints.values())
    assert len(new) == len(fingerprints) == 36
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    arr = archive[name]
                except ValueError:  # Object metadata is not a coordinate array.
                    continue
                if arr.shape[-2:] == (400, 2) and arr.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(points) in new for points in arr.reshape(-1, 400, 2)), path
    seed = 1916120301
    rng = random.Random(seed)
    labels = list(ARMS)
    rng.shuffle(labels)
    orders = [[labels[(i+j)%4] for j in (0, 1, 3, 2)] for i in range(4)]
    for k, batch in enumerate(batches):
        rng.shuffle(batch)
        for i, case in enumerate(batch):
            rotated = list(orders)
            rng.shuffle(rotated)
            case['blocks'] = [{'seed': 1916120400+100*k+4*i+j, 'order': rotated[j]} for j in range(4)]
        for dist in base.DIST:
            part = [c for c in batch if c['dist'] == dist]
            balance = Counter((arm, pos) for c in part for b in c['blocks'] for pos, arm in enumerate(b['order']))
            assert len(part) == 4 and len(balance) == 16 and set(balance.values()) == {4}
    for i, case in enumerate(smoke):
        case['blocks'] = [{'seed': 1916120900+i*10+j, 'order': orders[j]} for j in range(2)]
    for case in (*batches[0], *batches[1], *smoke):
        case['coordinate_seed'] = case.pop('seed')+3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
    locked = [Path(__file__), DESIGN, frozen.PLAN, DATA]
    plan = {k: old[k] for k in ('ants', 'neighbors', 'directed_neighbors', 'far_multiplier', 'accept_epsilon',
                               'pairs_per_repair', 'deadlines', 'baseline_iterations', 'target_iterations',
                               'target_seed_offset', 'cpu_limit', 'attempt_limit', 'references', 'arms')}
    plan.update(files={**old['files'], **{str(p): sha(p) for p in locked}}, source_protocol_sha256=sha(frozen.PLAN),
                maps={**dict(zip(BATCHES, batches)), 'smoke': smoke}, deduplicated_against=list(map(str, sorted(history))),
                order_seed=seed, bootstrap_seed=1916120333, bootstrap_draws=20000, seeds_per_map=4,
                family={key: list(value) for key, value in FAMILY.items()}, alpha=.05, one_sided_tail=.05/8,
                quality_margin_pp=.25, time_ratio_margin=.9, final_loss_limit_pp=.25, hit_loss_limit_pp=5.,
                torch_threads=1, python=sys.version, python_executable=sys.executable,
                numpy=np.__version__, torch=str(torch.__version__), api_calls=0)
    write(PLAN, plan)
    return plan


def pause_reason():
    if (OUT / 'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def check_pause():
    if reason := pause_reason():
        raise InterruptedError(reason)


def measure(folder, case, block, archive, models, solve, aco, plan, test_pause=False):
    points, seed, order = archive[case['id']], block['seed'], block['order']
    assert base.fingerprint(points) == case['coordinate_sha256']
    tag = frozen.frozen.identity(case, seed, sha(PLAN))
    name = frozen.frozen.block_path(case, seed)
    ref_path = folder / 'references' / name
    if ref_path.exists():
        ref = load_block(ref_path, tag)
    else:
        check_pause()
        b0 = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        goal_seed = seed+plan['target_seed_offset']
        goal = solve(points, goal_seed, models['SO_05'], aco, max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': b0['trace'][-1]['objective'],
               'target': goal['trace'][-1]['objective'], 'target_seed': goal_seed}
        assert all(math.isfinite(ref[key]) and ref[key] > 0 for key in ('target', 'baseline'))
        save_block(ref_path, ref)
    tag = {**tag, 'reference_sha256': sha(ref_path)}
    final = folder / 'raw' / name
    if final.exists():
        rec = load_block(final, tag)
        assert rec['reason'] is None and rec['order'] == order and set(rec['records']) == set(ARMS)
        return rec
    for attempt in range(plan['attempt_limit']):
        check_pause()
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
            record = frozen.trajectory(points, seed, models[base.REFERENCE], aco, arm, ref, plan)
            after = base.monitor.ticks()
            cpu = 1-(after[0]-before[0])/max(1, after[1]-before[1])
            row['records'][arm] = {**record, 'cpu_busy': cpu}
            reason = pause_reason()
            if reason or cpu > plan['cpu_limit'] or test_pause:
                row['reason'] = reason or ('system_cpu' if cpu > plan['cpu_limit'] else 'acceptance_pause')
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
    final = folder / 'verified.json'
    if final.exists():
        assert read(final)['protocol_sha256'] == sha(PLAN)
        return
    smoke = plan['maps']['smoke'][0]
    first, second = smoke['blocks']
    checks = folder / 'rule_checks.json'
    if not checks.exists():
        coords, seed = archive[smoke['id']], first['seed']
        ref = {'baseline': 1, 'target': 0}
        records = {arm: frozen.trajectory(coords, seed, models[base.REFERENCE], aco, arm, ref, plan, fixed=48)
                   for arm in ARMS}
        assert all(len(r['trace']) == 48 and not r['algorithm_error'] for r in records.values())
        for arm, record in records.items():
            frozen.verify_repairs(record, plan['arms'][arm]['repair_steps'], plan, timed=False)
        def native(rec):
            return [(x['iteration'], x['objective'], x['pheromone_sha256'], rec['routes'][x['route_key']])
                    for x in rec['trace']]
        assert native(records[C]) == native(records[Q])
        assert any(r['step'] == 2 and r['accepted'] for r in records[Q]['repairs'])
        events = [{'seconds': 1.98, 'objective': 14, 'route_key': '10:raw', 'source': 'raw'},
                  {'seconds': 1.99, 'objective': 12, 'route_key': '10:repair', 'source': 'repair'},
                  {'seconds': 2.01, 'objective': 10, 'route_key': '10:repair2', 'source': 'repair'}]
        row = prior.score_events(events, [], {'baseline': 20, 'target': 11})
        assert row['snapshots']['2s'] == events[1] and row['hit_event'] == events[2]
        write(checks, {'fixed_iterations': 48, 'raw_and_pheromone_equal': True,
                       'both_repair_events_and_cutoffs_verified': True})
    measure(folder, smoke, first, archive, models, solve, aco, plan)
    complete = folder / 'raw' / frozen.frozen.block_path(smoke, first['seed'])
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
    partials = [row for p in (folder / 'attempts').glob('*.json')
                if (row := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(partials) == len(partials[0]['records']) == 1 and resumed['attempt'] > partials[0]['attempt']
    assert read(marker)['first_sha256'] == sha(complete) and resumed['order'] == partials[0]['order']
    write(final, {'protocol_sha256': sha(PLAN), 'checks_sha256': sha(checks),
                  'completed_block_sha256': sha(complete), 'replacement_attempt': resumed['attempt']})
    print('Acceptance complete: 48 native iterations, two repair events, deadlines, and resume.', flush=True)


def collect(archive, models, solve, aco, plan):
    folder = OUT / 'confirmation'
    prior.prior.folders(folder)
    results = []
    for batch in BATCHES:
        for case in plan['maps'][batch]:
            for block in case['blocks']:
                results.append(measure(folder, case, block, archive, models, solve, aco, plan))
                count = len(results)
                write(OUT / 'state.json', {'status': 'running', 'batch': batch, 'blocks': count,
                                           'total': TOTAL, 'api_calls': 0})
                if count == 1 or count % 8 == 0:
                    print(f'Independent mechanism confirmation: {count}/{TOTAL} paired blocks', flush=True)
    assert len(results) == len(list((folder / 'raw').glob('*.json'))) == TOTAL
    return results


def summarize(blocks, plan):
    folder = OUT / 'confirmation'
    cases = [case for batch in BATCHES for case in plan['maps'][batch]]
    batch_of = {case['id']: batch for batch in BATCHES for case in plan['maps'][batch]}
    rows = []
    for block in blocks:
        map_id = block['identity']['map']
        for arm in ARMS:
            record = block['records'][arm]
            if not record['algorithm_error']:
                frozen.verify_repairs(record, plan['arms'][arm]['repair_steps'], plan, timed=True)
            row = frozen.frozen.row_metrics(block, arm)
            assert row['cpu_busy'] <= plan['cpu_limit']
            hit = record['hit_event'] or {}
            rows.append({'batch': batch_of[map_id], **row, 'hit_iteration': hit.get('iteration'),
                         'hit_on_step2': int(hit.get('route_key', '').endswith(':repair2')),
                         'step2_count': sum(r['step'] == 2 for r in record['repairs']),
                         'step2_seconds': sum(r['duration'] for r in record['repairs'] if r['step'] == 2)})
    by = {(r['map'], r['seed'], r['arm']): r for r in rows}
    assert len(by) == len(rows) == 512
    cols = (*frozen.frozen.CORE, *frozen.frozen.COSTS, 'hit_on_step2', 'step2_count', 'step2_seconds')
    avg = frozen.last.previous.averages
    tab = []
    for case in cases:
        for arm in ARMS:
            own = [by[(case['id'], b['seed'], arm)] for b in case['blocks']]
            tab.append({'batch': batch_of[case['id']], 'map': case['id'], 'dist': case['dist'], 'arm': arm,
                        **avg(own, cols), 'failures': sum(r['failure'] for r in own), 'hits': sum(r['H'] for r in own)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', tab)
    grouped = {arm: [r for r in tab if r['arm'] == arm] for arm in ARMS}
    value = {arm: {k: np.array([r[k] for r in sample], dtype=float) for k in ('Q', 'T', 'F', 'H')}
             for arm, sample in grouped.items()}
    def compare(new, ref, draw, mask, tail):
        x, y = value[new], value[ref]
        return {'G2': runner.stats((y['Q']-x['Q'])[mask], draw, tail=tail),
                'T_ratio': runner.stats(x['T'][mask], draw, y['T'][mask], tail),
                'F_loss': runner.stats((x['F']-y['F'])[mask], draw, tail=tail),
                'H_delta': runner.stats(100*(x['H']-y['H'])[mask], draw, tail=tail)}
    reports = {}
    for name in ('pooled', *BATCHES, *base.DIST):
        mask = [name == 'pooled' or batch_of[c['id']] == name or c['dist'] == name for c in cases]
        picked = [c for c, yes in zip(cases, mask) if yes]
        if name in base.DIST:
            rng = np.random.default_rng(plan['bootstrap_seed'])
            draw = rng.integers(len(picked), size=(plan['bootstrap_draws'], len(picked)))
        else:
            draw = base.bootstrap(picked, plan)
        comparisons, iterations = {}, {}
        for arm in (Q, S):
            comparisons[arm], iterations[arm] = {}, {}
            for ref in (C, A, S if arm == Q else Q):
                comparisons[arm][ref] = compare(arm, ref, draw, mask,
                                                plan['one_sided_tail'] if name == 'pooled' else .025)
                pair = [(by[c['id'], b['seed'], arm]['hit_iteration'], by[c['id'], b['seed'], ref]['hit_iteration'])
                        for c in picked for b in c['blocks']]
                pair = [(a, b) for a, b in pair if a is not None and b is not None]
                iterations[arm][ref] = {'both_hit': len(pair),
                                         'delta_iterations': float(np.mean([a-b for a,b in pair])) if pair else None}
        overall = {}
        for arm, sample in grouped.items():
            items = [r for r, yes in zip(sample, mask) if yes]
            overall[arm] = {**avg(items, cols), 'hits': sum(r['hits'] for r in items),
                            'failures': sum(r['failures'] for r in items)}
        eligible = [Evaluation(arm, x['Q'], x['T']) for arm, x in overall.items()
                    if x['Q'] is not None and x['F'] is not None and not x['failures']]
        dominated = {a.candidate_id: [b.candidate_id for b in eligible if b.gap <= a.gap and b.seconds <= a.seconds
                                    and (b.gap < a.gap or b.seconds < a.seconds)] for a in eligible}
        reports[name] = {'overall': overall, 'comparisons': comparisons, 'hit_iterations': iterations,
                         'point_frontier': freeze(eligible)['front'], 'dominated_by': dominated}
    invalid = Counter(cause for path in (folder / 'attempts').glob('*.json')
                      if (cause := read(path)['row']['reason']) is not None)
    return reports, dict(invalid)


def decide(reports, plan):
    def series(arm, ref, metric):
        return [reports[k]['comparisons'][arm][ref][metric] for k in ('pooled', *BATCHES)]
    def check(series, direction, threshold):
        if not all(s is not None for s in series):
            return False
        if direction == 'lower':
            return series[0]['adjusted_lower'] > threshold and all(x['estimate'] > threshold for x in series[1:])
        return series[0]['adjusted_upper'] < threshold and all(x['estimate'] < threshold for x in series[1:])
    def margin(series, direction, threshold):
        if series[0] is None:
            return {'point': False, 'bound': False}
        a = series[0]
        if direction == 'lower':
            return {'point': a['estimate'] >= threshold, 'bound': a['adjusted_lower'] >= threshold}
        return {'point': a['estimate'] <= threshold, 'bound': a['adjusted_upper'] <= threshold}
    first = reports['pooled']
    def complete(arm):
        return (not first['overall'][arm]['failures'] and
                all(first['overall'][arm][k] is not None for k in ('Q', 'T', 'F', 'H')))
    guards = {}
    for arm in (Q, S):
        f = margin(series(arm, C, 'F_loss'), 'upper', plan['final_loss_limit_pp'])
        h = margin(series(arm, C, 'H_delta'), 'lower', -plan['hit_loss_limit_pp'])
        guards[arm] = {'complete': complete(arm) and complete(C), 'final_gap': f, 'hit_rate': h}
        guards[arm]['pass'] = guards[arm]['complete'] and all((*f.values(), *h.values()))
    directions = {}
    thresholds = {'G2': 0., 'T_ratio': 1.}
    for label, (arm, ref, metric, bound) in list(FAMILY.items())[:4]:
        metrics = series(arm, ref, metric)
        line = plan['quality_margin_pp'] if bound == 'lower' else plan['time_ratio_margin']
        directions[label] = {'direction_confirmed': complete(arm) and complete(ref) and
                             check(metrics, bound, thresholds[FAMILY[label][2]]),
                             'amplitude': margin(metrics, bound, line)}
    full_reference = guards[Q]['pass'] and all(directions[k]['direction_confirmed'] for k in
                                               ('double_G2_vs_C', 'double_T_ratio_vs_C'))
    crossing = ('double_G2_vs_strong', 'strong_T_ratio_vs_double')
    on_front = Q in first['point_frontier'] and S in first['point_frontier']
    pair = on_front and all(guards[a]['pass'] for a in (Q, S)) and all(
        directions[k]['direction_confirmed'] for k in crossing)
    table = {name: first['comparisons'][arm][ref][metric] for name, (arm, ref, metric, _) in FAMILY.items()}
    return {'double_two_metric_reference': full_reference,
            'double_quality_confirmed': guards[Q]['pass'] and directions['double_G2_vs_C']['direction_confirmed'],
            'complementary_direction_confirmed': pair,
            'complementary_practical_amplitude': pair and all(directions[k]['amplitude']['point'] for k in crossing),
            'directions': directions, 'guards': guards, 'primary_statistics': table, 'both_on_pooled_frontier': on_front}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Independent mechanism confirmation already completed.', flush=True)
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
        scores, invalid = summarize(blocks, plan)
        gate = decide(scores, plan)
        write(OUT / 'confirmation_decision.json', gate)
        write(OUT / 'summary.json', {'protocol_sha256': sha(PLAN), 'scores': scores, 'decision': gate,
                                     'invalid_attempts': invalid, 'maps': 32, 'blocks': TOTAL,
                                     'measurements': 512, 'api_calls': 0,
                                     'session_seconds': earlier+time.perf_counter()-started})
        write(status, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'api_calls': 0})
        print('Independent mechanism confirmation complete.', flush=True)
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
