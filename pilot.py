"""Compare frozen selection policies on paired TSP400 development and holdout data."""
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROCO = HERE.parent
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path[:0] = [str(HERE), str(ROCO)]
from meoh_adapter import compatibility_check, select, structure
import run_stage4rs_repeat as roco
import numpy as np
import torch

OUT = HERE / 'runs' / 'pilot01'
CAPS = {'2s': 2., '3.5s': 3.5, '5.09s': roco.timing.SHORT}
UPSTREAM = 'b099f2ca61887d0d6f87623e968d525b568a2ee7'
CONTROLS = roco.STRONG
read, write, sha = roco.read, roco.write, roco.sha


def prepare():
    for directory in (OUT, OUT / 'raw', OUT / 'datasets'):
        directory.mkdir(parents=True, exist_ok=True)
    destination = OUT / 'protocol.json'
    if destination.exists():
        result = read(destination)
        roco.timing.verify(result)
        return result

    frozen_path = roco.OUT / 'protocol/frozen_nominees.json'
    frozen = read(frozen_path)
    for cid, digest in frozen['candidate_sha256'].items():
        assert sha(roco.source(cid)) == digest, cid
    roco.timing.verify(read(roco.OUT / 'protocol/search.json'))
    data = OUT / 'datasets' / 'cases.npz'
    cases = roco.timing.datasets(data, {'development': 2, 'holdout': 3}, 4826113000)
    files = [Path(__file__), HERE / 'meoh_adapter.py', HERE / 'vendor/meoh_population.py',
             HERE / 'vendor/LICENSE-LLM4AD', frozen_path, data]
    files.extend(Path(p) for p in read(roco.OUT / 'protocol/search.json')['files'])
    files.extend(roco.source(cid) for cid in frozen['candidate_sha256'])
    protocol = {
        'upstream_commit': UPSTREAM, 'numpy': np.__version__, 'torch': str(torch.__version__),
        'instances': cases, 'ids': list(frozen['candidate_sha256']), 'controls': CONTROLS,
        'deadlines_seconds': CAPS, 'common_iterations_for_cost': 12, 'capacity': 3, 'api_calls': 0,
        'quality': 'B0@40-normalized gap at 5.09 seconds; use the last iteration fully completed before each deadline',
        'efficiency': 'Elapsed seconds to complete 12 ACO iterations including initialization, in the same trajectory',
        'comparison': 'Select three candidates per policy from development only; compare frozen pools on holdout. Hypervolume uses a common dev-derived normalization/reference. Bootstrap paired by distribution.',
        'load': 'Serial, shuffled per case; if DD2 or CPU busy above 25%, retain attempts and rerun the whole case',
        'files': {str(p): sha(p) for p in files},
    }
    write(destination, protocol)
    return protocol


def smoke():
    compatibility_check()
    old = roco.old
    solve, aco = old.fd.fc.setup()
    reference = roco.engine.model('SO_05')
    points = np.random.default_rng(72).random((40, 2))
    snapshot = solve(points, 72, reference, aco, max_iterations=40)['fixed']['40']
    trace = roco.timing.run_trace(points, 72, reference, aco, 1.)
    eligible = [row for row in trace['trace'] if row['iteration'] <= 40]
    assert trace['iterations'] >= 40 and eligible[-1]['objective'] == snapshot['objective']
    print('Confirmed objective direction, archive, parent selection, and fixed-iteration parity', flush=True)


def evaluate(cases, ids, arrays, solve, aco):
    models = {cid: roco.engine.model(cid) for cid in ids + ['B0']}
    monitor = roco.old.fd.monitor
    results = []
    for index, case in enumerate(cases):
        name, seed = case['id'], case['seed']
        final = OUT / 'raw' / f'{name}.json'
        if final.exists():
            saved = read(final)
            assert set(saved['records']) == set(ids)
            results.append(saved)
            continue
        points = arrays[name]
        base = solve(points, seed, models['B0'], aco, max_iterations=40)['fixed']['40']['objective']
        for attempt in range(20):
            path = OUT / 'raw' / f'{name}_attempt{attempt}.json'
            if path.exists():
                saved = read(path)
                if saved['valid']:
                    break
                continue
            order = ids.copy()
            random.Random(seed + 17 * attempt).shuffle(order)
            records = {}
            for cid in order:
                if monitor.dd2_running() or (OUT / 'STOP').exists():
                    write(path, {'valid': False, 'records': records, 'interrupted': True})
                    raise SystemExit(2)
                a = monitor.ticks()
                run = solve(points, seed, models[cid], aco, deadlines=CAPS, max_iterations=12)
                b = monitor.ticks()
                busy = 1 - (b[0] - a[0]) / max(1, b[1] - a[1])
                snapshots = {label: entry['snapshot'] for label, entry in run['timed'].items()}
                records[cid] = {'gap': {label: 100 * (row['objective'] / base - 1)
                                        for label, row in snapshots.items()},
                                'seconds12': run['trace'][11]['seconds'], 'busy': busy,
                                'routes': {label: run['routes'][row['route_key']] for label, row in snapshots.items()}}
                if busy > .25 or monitor.dd2_running():
                    break
            saved = {'case': case, 'baseline': base, 'records': records,
                     'valid': len(records) == len(ids) and all(v['busy'] <= .25 for v in records.values())
                     and not monitor.dd2_running()}
            write(path, saved)
            if saved['valid']:
                break
            print(f'{name} had a noisy block, retained for audit', flush=True)
        else:
            raise RuntimeError(f'Could not measure {name} under stable load')
        write(final, saved)
        results.append(saved)
        print(f'{name}: {index + 1}/{len(cases)} saved', flush=True)
    return results


def points(rows, ids):
    return np.array([[[r['records'][cid]['gap']['5.09s'], r['records'][cid]['seconds12']]
                      for cid in ids] for r in rows])


def hypervolume(points, low, span):
    normalized = (points - low) / span
    ceiling = 1.5
    height, area = ceiling, 0.
    for x, y in sorted(map(tuple, normalized)):
        if x < ceiling and y < height:
            area += (ceiling - x) * (height - y)
            height = y
    return float(area)


def run():
    roco.engine.OUT = roco.OUT
    roco.engine.source = roco.source
    smoke()
    protocol = prepare()
    solve, aco = roco.old.fd.fc.setup()
    all_ids = protocol['ids']
    with np.load(OUT / 'datasets' / 'cases.npz') as arrays:
        dev = evaluate(protocol['instances']['development'], all_ids, arrays, solve, aco)
        dev_points = points(dev, all_ids).mean(0)
        objectives = dict(zip(all_ids, dev_points.tolist()))
        structures = {cid: structure(roco.engine.parameters(cid)) for cid in all_ids}
        groups = select(all_ids, objectives, structures, protocol['capacity'])
        freeze_path = OUT / 'frozen_selection.json'
        freeze = {'groups': groups, 'development_objectives': objectives,
                  'holdout_ids': sorted(set(sum(groups.values(), []) + CONTROLS))}
        if freeze_path.exists():
            assert read(freeze_path) == freeze
        else:
            write(freeze_path, freeze)
        print(f'Selection frozen: {groups}', flush=True)
        ids = freeze['holdout_ids']
        test = evaluate(protocol['instances']['holdout'], ids, arrays, solve, aco)

    measured = points(test, ids)
    means = measured.mean(0)
    low = dev_points.min(0)
    span = np.maximum(np.ptp(dev_points, axis=0), 1e-12)
    policy_ids = {key: [ids.index(cid) for cid in group] for key, group in groups.items()}
    rng = np.random.default_rng(4936113000)
    draws = np.concatenate([rng.integers(k, k + 3, size=(5000, 3)) for k in range(0, 12, 3)], axis=1)
    boots = measured[draws].mean(axis=1)
    metrics = {}
    for name, columns in policy_ids.items():
        samples = [hypervolume(m[columns], low, span) for m in boots]
        metrics[name] = {'hypervolume': hypervolume(means[columns], low, span), 'samples': np.array(samples)}
    result = {'development_instances': len(dev), 'holdout_instances': len(test), 'holdout_profiles': len(ids),
              'groups': groups, 'api_calls': 0,
              'holdout': {cid: {'mean_seconds12': float(means[i, 1]),
                                'gap_by_budget': {label: float(np.mean([r['records'][cid]['gap'][label] for r in test]))
                                                  for label in CAPS}} for i, cid in enumerate(ids)},
              'hypervolume': {key: val['hypervolume'] for key, val in metrics.items()},
              'meoh_minus_controls_hv_ci95': {key: np.quantile(metrics['meoh']['samples'] - metrics[key]['samples'],
                                                              [.025, .975]).tolist()
                                              for key in ('quality_only', 'pareto')}}
    write(OUT / 'summary.json', result)
    print('Independent offline policy comparison complete', flush=True)


if __name__ == '__main__':
    run()
