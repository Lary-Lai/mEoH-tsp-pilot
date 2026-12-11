"""Frozen twelve-configuration TSP400 screen from C, with no API calls."""

import argparse
from collections import Counter
import json
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_directed_repair_search as interface
import directed_two_opt_reference_panel as panel
from final_archive import Evaluation, freeze
import numpy as np
import torch

frozen, base, runner, prior = panel.frozen, panel.base, panel.runner, panel.prior
read, write, sha = panel.read, panel.write, panel.sha
save_block, load_block = panel.save_block, panel.load_block
OUT = panel.OUT.parent / '20261203_从C出发的12配置零API筛选'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_从强起点C接回双目标EoH_20261203.txt')
C, A = panel.C, panel.A_REPAIR
TOTAL = 32
CHECKPOINTS = (4, 8, 12)


def candidate(spec, models):
    if set(spec) != {'construction', 'near', 'repair_pairs'}:
        raise ValueError('Expected construction, near, and repair_pairs')
    spec = dict(spec)
    budget = spec.pop('repair_pairs', None)
    if type(budget) is not int or budget not in (128, 256):
        raise ValueError('repair_pairs must be 128 or 256')
    spec = interface.design({**spec, 'repair': True}, models)
    return {**spec, 'repair_pairs': budget}


def settings(old):
    baseline = read(Path(old['references'][base.REFERENCE]))
    fields = ('mix', 'rank_power', 'density_power', 'k')
    assert tuple(baseline[k] for k in fields) == (.360029, 1.340191, .727259, 8)
    params = {'variant1': (.30, 1.20, .85, 6), 'variant2': (.39, 1.38, .72, 9)}
    sources = dict(old['references'])
    variants = OUT / 'candidate_models'
    variants.mkdir(exist_ok=True)
    for name, values in params.items():
        config, _ = interface.search.validate_proposal(json.dumps({**baseline, **dict(zip(fields, values))}))
        assert tuple(config[k] for k in fields) == values
        path = variants / f'{name}.json'
        write(path, config)
        sources[name] = str(path)
    arms = {}
    for model in (base.REFERENCE, *params):
        for near in (False, True):
            for budget in (128, 256):
                label = f'{model}_{"near" if near else "full"}_{budget}'
                if model == base.REFERENCE and budget == 256:
                    label = C if near else A
                spec = candidate({'construction': model, 'near': near, 'repair_pairs': budget}, sources)
                arms[label] = {'model': spec['construction'], 'near': spec['near'], 'repair': spec['repair'],
                               'repair_pairs': budget}
    assert len(arms) == len({json.dumps(v, sort_keys=True) for v in arms.values()}) == 12
    for label in (C, A):
        assert {k: v for k, v in arms[label].items() if k != 'repair_pairs'} == old['arms'][label]
    return arms, {k: sources[k] for k in (base.REFERENCE, *params, 'B0', 'SO_05')}


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(panel.PLAN)
    base.timing.verify(old)
    assert read(panel.OUT / 'state.json')['status'] == 'completed'
    arms, sources = settings(old)
    parts = base.timing.datasets(DATA, {'screen_smoke': 1, 'batch1': 2, 'batch2': 2}, 7926120300)
    smoke, first, second = (parts[key] for key in ('screen_smoke', 'batch1', 'batch2'))
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {name: base.fingerprint(archive[name]) for name in archive.files}
    new_hashes = set(fingerprints.values())
    assert len(new_hashes) == 20
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    array = archive[name]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in new_hashes for p in array.reshape(-1, 400, 2)), path
    order_seed = 1886120301
    rng = random.Random(order_seed)
    labels = list(arms)
    rng.shuffle(labels)
    pattern = (0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6)
    orders = [[labels[(offset+i)%12] for i in pattern] for offset in range(12)]
    rng.shuffle(orders)
    used = Counter()
    for i, batch in enumerate((first, second)):
        rng.shuffle(batch)
        assert Counter(case['dist'] for case in batch) == dict.fromkeys(base.DIST, 2)
        batch_orders = orders + orders[4*i:4*i+4]
        rng.shuffle(batch_orders)
        for j, case in enumerate(batch):
            case['blocks'] = [{'seed': 1886120400+50*i+2*j+k, 'order': batch_orders[2*j+k]}
                              for k in range(2)]
        counts = Counter((arm, pos) for order in batch_orders for pos, arm in enumerate(order))
        assert len(counts) == 144 and set(counts.values()) == {1, 2}
        used.update(counts)
    assert len(used) == 144 and set(used.values()) == {2, 3}
    for i, case in enumerate(smoke):
        case['blocks'] = [{'seed': 1886120900+i*10+j, 'order': orders[j]} for j in range(2)]
    for case in (*first, *second, *smoke):
        case['coordinate_seed'] = case.pop('seed') + 3000000000
        case['coordinate_sha256'] = fingerprints[case['id']]
    rest = sorted(set(arms)-{C})
    rng.shuffle(rest)
    locked = [Path(__file__), DESIGN, panel.PLAN, Path(interface.__file__), DATA, *map(Path, sources.values())]
    for path in [Path(v) for v in sources.values()]:
        if str(path) in old['files']:
            assert sha(path) == old['files'][str(path)]
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'source_protocol_sha256': sha(panel.PLAN), 'maps': {'batch1': first, 'batch2': second, 'smoke': smoke},
            'references': sources, 'fixed_controls': [C, A], 'arms': arms, 'order_seed': order_seed,
            'replay_order': [C, *rest], 'replay_checkpoints': list(CHECKPOINTS), 'api_calls': 0,
            'bootstrap_seed': 1886120333, 'bootstrap_draws': 20000, 'seeds_per_map': 2,
            'deduplicated_against': [str(path) for path in sorted(history)],
            'thresholds': {'quality_pp': .25, 'quality_time_cap': 1.10, 'speed_ratio': .90,
                           'speed_quality_loss_pp': .25, 'last_loss_pp': .25, 'hit_loss_pp': 5.}}
    write(PLAN, plan)
    return plan


def trajectory(points, seed, models, aco, arm, ref, plan, fixed=None):
    spec = plan['arms'][arm]
    timing = {**plan, 'pairs_per_repair': spec['repair_pairs']}
    return panel.trajectory(points, seed, models[spec['model']], aco, spec, ref, timing, fixed=fixed)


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
        base_path = solve(points, seed, models['B0'], aco, max_iterations=plan['baseline_iterations'])
        target_seed = seed + plan['target_seed_offset']
        goal = solve(points, target_seed, models['SO_05'], aco, max_iterations=plan['target_iterations'])
        ref = {'identity': tag, 'baseline': base_path['trace'][-1]['objective'],
               'target': goal['trace'][-1]['objective'], 'target_seed': target_seed}
        assert all(math.isfinite(ref[k]) and ref[k] > 0 for k in ('baseline', 'target'))
        save_block(ref_path, ref)
    tag = {**tag, 'reference_sha256': sha(ref_path)}
    final = folder / 'raw' / name
    if final.exists():
        row = load_block(final, tag)
        assert row['reason'] is None and row['order'] == order and set(row['records']) == set(plan['arms'])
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
            record = trajectory(points, seed, models, aco, arm, ref, plan)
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
    assert row['order'] == order and set(row['records']) == set(plan['arms'])
    save_block(final, row)
    return row


def validate(archive, models, solve, aco, plan):
    out = OUT / 'acceptance'
    prior.prior.folders(out)
    verified = out / 'verified.json'
    if verified.exists():
        assert read(verified)['protocol_sha256'] == sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    first, second = case['blocks']
    evidence = out / 'rule_checks.json'
    if not evidence.exists():
        points, ref = archive[case['id']], {'target': 0, 'baseline': 1}
        score, seed = models[base.REFERENCE], first['seed']
        previous = read(panel.PLAN)
        checks = {}
        for arm in (C, A):
            baseline = panel.trajectory(points, seed, score, aco, previous['arms'][arm], ref, previous, fixed=48)
            actual = trajectory(points, seed, models, aco, arm, ref, plan, fixed=48)
            assert len(actual['trace']) == 48 and not actual['algorithm_error']
            for field in ('trace', 'repairs'):
                def untimed(items):
                    return [{k: v for k, v in row.items() if k not in
                             ('seconds', 'duration', 'selection_seconds', 'swap_seconds')} for row in items]
                assert untimed(actual[field]) == untimed(baseline[field])
            assert actual['routes'] == baseline['routes']
            checks[arm] = len(actual['repairs'])
        matrix = runner.distances(points).astype(np.float32)
        nearest = frozen.neighbor_table(matrix, plan['directed_neighbors'])
        route = np.asarray(actual['routes'][actual['trace'][0]['route_key']])
        small, _, _ = frozen.best_pair(matrix, route, nearest, 128)
        large, _, _ = frozen.best_pair(matrix, route, nearest, 256)
        assert len(small) == len(set(small)) == 128 and set(small) < set(large)
        assert all(1 < j-i < len(route)-1 for i, j in small)
        for invalid in (True, 127, 384, None):
            try:
                candidate({'construction': base.REFERENCE, 'near': True, 'repair_pairs': invalid}, plan['references'])
            except ValueError:
                pass
            else:
                raise AssertionError(f'Invalid budget accepted: {invalid}')
        write(evidence, {'fixed_iterations': 48, 'frozen_trace_and_repairs_match': checks,
                         '128_pair_prefix_legal_and_unique': True, 'invalid_budgets_rejected': True})
    measure(out, case, first, archive, models, solve, aco, plan)
    first_file = out / 'raw' / frozen.block_path(case, first['seed'])
    marker = out / 'paused.json'
    if not marker.exists():
        try:
            measure(out, case, second, archive, models, solve, aco, plan, test_pause=True)
        except InterruptedError as exc:
            if str(exc) == 'acceptance_pause':
                write(marker, {'first_sha256': sha(first_file)})
            raise
        raise AssertionError('Expected interrupted smoke block')
    resumed = measure(out, case, second, archive, models, solve, aco, plan)
    pauses = [row for p in (out / 'attempts').glob('*.json')
              if (row := read(p)['row'])['reason'] == 'acceptance_pause']
    assert len(pauses) == len(pauses[0]['records']) == 1 and resumed['attempt'] > pauses[0]['attempt']
    assert resumed['order'] == pauses[0]['order'] and read(marker)['first_sha256'] == sha(first_file)
    write(verified, {'protocol_sha256': sha(PLAN), 'rule_checks_sha256': sha(evidence),
                     'first_block_sha256': sha(first_file), 'replacement_attempt': resumed['attempt']})
    print('Acceptance complete: frozen trajectories, legal 128-pair prefix and resume.', flush=True)


def collect(archive, models, solve, aco, plan):
    folder = OUT / 'screen'
    prior.prior.folders(folder)
    results = []
    for batch in ('batch1', 'batch2'):
        for case in plan['maps'][batch]:
            for block in case['blocks']:
                results.append(measure(folder, case, block, archive, models, solve, aco, plan))
                count = len(results)
                write(OUT / 'state.json', {'status': 'running', 'batch': batch,
                                           'blocks': count, 'total': TOTAL, 'api_calls': 0})
                if count == 1 or count % 4 == 0:
                    print(f'Screen: {count}/{TOTAL} all-candidate blocks', flush=True)
    assert len(results) == len(list((folder / 'raw').glob('*.json'))) == TOTAL
    return results


def averages(rows, metrics):
    return {k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None
            for k in metrics}


def aggregate(blocks, plan):
    folder = OUT / 'screen'
    batch_by_case = {c['id']: batch for batch in ('batch1', 'batch2') for c in plan['maps'][batch]}
    rows = []
    for block in blocks:
        batch = batch_by_case[block['identity']['map']]
        for arm in plan['arms']:
            item = frozen.row_metrics(block, arm)
            assert item['cpu_busy'] <= plan['cpu_limit']
            assert all(r['evaluated'] == plan['arms'][arm]['repair_pairs'] for r in block['records'][arm]['repairs'])
            rows.append({'batch': batch, **item})
    keyed = {(r['map'], r['seed'], r['arm']): r for r in rows}
    assert len(keyed) == len(rows) == 384
    columns = (*frozen.CORE, *frozen.COSTS)
    maps = []
    for batch in ('batch1', 'batch2'):
        for case in plan['maps'][batch]:
            for arm in plan['arms']:
                group = [keyed[(case['id'], b['seed'], arm)] for b in case['blocks']]
                maps.append({'batch': batch, 'map': case['id'], 'dist': case['dist'], 'arm': arm,
                             **averages(group, columns), 'failures': sum(r['failure'] for r in group),
                             'hits': sum(r['H'] for r in group)})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    runner.csv_atomic(folder / 'per_map.csv', maps)
    scores = {}
    for batch in ('batch1', 'batch2', 'pooled'):
        subset = [r for r in maps if batch == 'pooled' or r['batch'] == batch]
        grouped = {arm: [r for r in subset if r['arm'] == arm] for arm in plan['arms']}
        overall = {arm: {**averages(items, columns), 'failures': sum(r['failures'] for r in items),
                         'hits': sum(r['hits'] for r in items)} for arm, items in grouped.items()}
        cases = plan['maps']['batch1']+plan['maps']['batch2'] if batch == 'pooled' else plan['maps'][batch]
        draws = base.bootstrap(cases, plan)
        vectors = {arm: {k: np.array([r[k] for r in items], dtype=float) for k in ('Q', 'T', 'F', 'H')}
                   for arm, items in grouped.items()}
        vs = {}
        for arm, v in vectors.items():
            vs[arm] = {}
            for ref in (C, A):
                g = vectors[ref]
                vs[arm][ref] = {'G2_pp': runner.stats(g['Q']-v['Q'], draws),
                               'T_ratio': runner.stats(v['T'], draws, g['T']),
                               'G_final_pp': runner.stats(g['F']-v['F'], draws),
                               'H_delta_pp': runner.stats(100*(v['H']-g['H']), draws)}
        usable = [Evaluation(arm, row['Q'], row['T']) for arm, row in overall.items()
                  if row['Q'] is not None and row['F'] is not None and not row['failures']]
        scores[batch] = {'overall': overall, 'comparisons': vs, 'point_frontier': freeze(usable)['front']}
    invalid = Counter(reason for path in (folder / 'attempts').glob('*.json')
                      if (reason := read(path)['row']['reason']) is not None)
    return scores, dict(invalid)


def replay(scores, plan):
    result = {}
    for name in ('batch1', 'batch2'):
        rounds = []
        for count in plan['replay_checkpoints']:
            known = plan['replay_order'][:count]
            rows = []
            for arm in known:
                row = scores[name]['overall'][arm]
                if row['Q'] is not None and row['F'] is not None and not row['failures']:
                    rows.append(Evaluation(arm, row['Q'], row['T']))
            so, pareto = [[row.candidate_id for row in interface.search.parents(method, rows)] if rows else []
                          for method in ('SO', 'PARETO')]
            rounds.append({'available': known, 'count': count, 'quality_parents': so,
                           'pareto_parents': pareto, 'pareto_only': [p for p in pareto if p not in so]})
        result[name] = rounds
    return result


def decide(scores, rounds, plan):
    thresholds = plan['thresholds']
    pooled = scores['pooled']
    def effect(name, group, ref, metric):
        data = scores[group]['comparisons'][name][ref][metric]
        return data['estimate'] if data else None
    result = {}
    for arm in plan['replay_order'][1:]:
        if arm == A:
            continue
        c = pooled['comparisons'][arm][C]
        a = pooled['comparisons'][arm][A]
        valid = (not any(pooled['overall'][name]['failures'] for name in (arm, C, A))
                 and all(m is not None for m in (*c.values(), *a.values())))
        quality = valid and c['G2_pp']['estimate'] >= thresholds['quality_pp'] and c['T_ratio']['estimate'] <= thresholds['quality_time_cap']
        speed = valid and a['T_ratio']['estimate'] <= thresholds['speed_ratio'] and c['G2_pp']['estimate'] >= -thresholds['speed_quality_loss_pp']
        guards = valid and c['G_final_pp']['estimate'] >= -thresholds['last_loss_pp'] and c['H_delta_pp']['estimate'] >= -thresholds['hit_loss_pp']
        frontier = {batch: arm in scores[batch]['point_frontier'] and all(
                          scores[batch]['overall'][ref]['Q'] is not None for ref in (A, C)) for batch in rounds}
        q_direction = valid and all(effect(arm, batch, C, 'G2_pp') > 0 for batch in rounds)
        t_direction = valid and all(effect(arm, batch, A, 'T_ratio') < 1 for batch in rounds)
        pareto_only = {batch: [r['count'] for r in steps if r['count'] in (8, 12) and arm in r['pareto_only']]
                       for batch, steps in rounds.items()}
        result[arm] = {'valid': valid, 'quality_amplitude': quality, 'speed_amplitude': speed,
                       'quality_direction_both': q_direction, 'speed_direction_both': t_direction,
                       'guards': guards, 'frontier_by_batch': frontier, 'pareto_only_at': pareto_only,
                       'promoted': guards and all(frontier.values()) and all(pareto_only.values()) and (
                           (quality and q_direction) or (speed and t_direction))}
    names = [arm for arm, value in result.items() if value['promoted']]
    return {'promoted': bool(names), 'candidates': names, 'by_candidate': result}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Screen already completed.', flush=True)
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
        scores, invalid = aggregate(blocks, plan)
        rounds = replay(scores, plan)
        gate = decide(scores, rounds, plan)
        write(OUT / 'parent_replay.json', rounds)
        write(OUT / 'screen_decision.json', gate)
        write(OUT / 'summary.json', {'protocol_sha256': sha(PLAN), 'scores': scores, 'decision': gate,
                                     'invalid_attempts': invalid, 'maps': 16, 'blocks': TOTAL,
                                     'measurements': 384, 'api_calls': 0,
                                     'session_seconds': earlier+time.perf_counter()-started})
        write(status, {'status': 'completed', 'blocks': TOTAL, 'total': TOTAL, 'api_calls': 0})
        print(f'Screen complete. Promoted: {gate["promoted"]}', flush=True)
        return 0
    except InterruptedError as exc:
        current = read(status) if status.exists() else {'blocks': 0, 'total': TOTAL}
        write(status, {**current, 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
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
