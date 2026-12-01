"""Independent validation of frozen nominees from the calibrated online search."""
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrated_search as search
import numpy as np

cal, pilot, engine = search.calibration, search.pilot, search.engine
read, write, sha = search.read, search.write, search.sha
OUT = HERE / 'runs/calibrated_holdout01'
DATA = OUT / 'datasets/cases.npz'
PLAN = OUT / 'protocol.json'
QUALITY = 'C2_MEOH_22'
SPEED = 'C2_MEOH_14'
REPEATS = 4


def prepare():
    for folder in (OUT / 'raw', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        protocol = read(PLAN)
        search.old.timing.verify(protocol)
        return protocol
    search_plan = search.OUT / 'protocol.json'
    original = read(search_plan)
    search.old.timing.verify(original)
    assert read(search.OUT / 'checkpoints/state.json') == {'status': 'completed', 'responses': 216}
    frozen_path = search.OUT / 'frozen_nominees.json'
    frozen = read(frozen_path)
    ids = list(frozen['candidate_sha256'])
    assert len(ids) == 35
    assert frozen['batches']['batch2']['24']['MEOH'][:2] == [QUALITY, SPEED]
    for cid, digest in frozen['candidate_sha256'].items():
        assert sha(search.source(cid)) == digest, cid
    cases = search.old.timing.datasets(DATA, {'holdout': REPEATS}, 5326113000)['holdout']
    previous = [path for path in HERE.glob('runs/*/datasets/*.npz') if path != DATA]
    with np.load(DATA) as z:
        new = {array.tobytes() for array in z.values()}
    for path in previous:
        with np.load(path) as z:
            assert not new & {array.tobytes() for array in z.values()}, path
    for index, case in enumerate(cases):
        case['seed'] = 1552611000 + index
    search_report = search.OUT / 'reports/search_summary.json'
    points = np.asarray([(row['gap'], row['seconds'])
                         for batch in read(search_report)['batches'].values()
                         for arm in batch['24'].values() for row in arm['evaluations']])
    paths = [Path(__file__), search_report, search_plan, frozen_path, DATA,
             *(Path(p) for p in original['files']), *(search.source(cid) for cid in ids)]
    protocol = {
        'cases': cases, 'ids': ids, 'references': frozen['references'], 'batches': frozen['batches'],
        'quality_targets': original['quality_targets'], 'budgets': original['caps'], 'api_calls': 0,
        'objectives': '5.09-second gap and mean time to the two frozen SO_05 quality targets. Charge 5.09 s for a missed target and report hit rate. Also report 2 s and 3.5 s gap.',
        'primary': 'MEoH minus Pareto gain in pooled-reference hypervolume at round 24. Require positive batch contrast in at least 2/3 batches and paired 95% lower bound above zero.',
        'reference': {'low': points.min(0).tolist(), 'span': np.maximum(np.ptp(points, axis=0), 1e-12).tolist(),
                      'ceiling_normalized': [1.5, 1.5]},
        'speed_endpoint': SPEED, 'quality_endpoint': QUALITY,
        'endpoints': 'Quality endpoint must improve 5.09s gap by >=0.25 pp with adjusted upper <0 vs all three strong references. Speed endpoint must be >=10% faster by point estimate, adjusted speed upper <1 and adjusted gap upper <=0.25 pp, and have no fewer observed target hits vs all three. Pairwise tradeoff requires uninterrupted two-sided 95% intervals in opposite directions for quality and speed. Bonferroni upper bounds across nine strong-reference tests.',
        'timing': 'Serial single-thread; shuffled order per case and seed. Preserve invalid attempts and rerun the case when DD2 or >25% processor load intervenes.',
        'bootstrap': '10000 paired resamples stratified by the four distributions. Search batches fixed; not an interval over future search seeds.',
        'files': {str(p): sha(p) for p in paths},
    }
    write(PLAN, protocol)
    return protocol


def stopped():
    return (OUT / 'STOP').exists() or search.MONITOR.dd2_running()


def measure(case, points, models, protocol, solve, aco):
    name, seed = case['id'], case['seed']
    directory = OUT / 'raw'
    final = directory / f'{name}.json'
    if final.exists():
        data = read(final)
        assert set(data['records']) == set(protocol['ids'])
        return data
    reference_path = directory / f'{name}_reference.json'
    if not reference_path.exists():
        baseline = solve(points, seed, models['B0'], aco, max_iterations=40)['fixed']['40']['objective']
        targets = cal.quality_targets(points, seed, solve, aco, protocol['quality_targets'])
        write(reference_path, {'baseline': baseline, 'targets': targets})
    ref = read(reference_path)
    for attempt in range(20):
        if stopped():
            raise SystemExit(2)
        path = directory / f'{name}_attempt{attempt:02d}.json'
        if path.exists():
            data = read(path)
        else:
            order = protocol['ids'].copy()
            random.Random(seed + 17 * attempt).shuffle(order)
            records = {}
            for cid in order:
                if stopped():
                    write(path, {'valid': False, 'records': records, 'interrupted': True})
                    raise SystemExit(2)
                start = search.MONITOR.ticks()
                result = cal.timed(points, seed, models[cid], solve, aco)
                end = search.MONITOR.ticks()
                busy = 1 - (end[0] - start[0]) / max(1, end[1] - start[1])
                snapshots = {key: row['snapshot'] for key, row in result['timed'].items()}
                records[cid] = {
                    'busy': busy, 'seconds12': result['trace'][11]['seconds'],
                    'targets': cal.attainment(result, ref['targets']),
                    'gap': {key: 100 * (row['objective'] / ref['baseline'] - 1) for key, row in snapshots.items()},
                    'routes': {key: result['routes'][row['route_key']] for key, row in snapshots.items()},
                }
                if busy > .25 or stopped():
                    break
            data = {'case': case, **ref, 'records': records,
                    'valid': len(records) == len(order) and all(r['busy'] <= .25 for r in records.values())
                    and not stopped()}
            write(path, data)
            if not data['valid']:
                print(f'{name}: retained noisy or interrupted block; will rerun full case', flush=True)
        if data['valid']:
            write(final, data)
            return data
    raise RuntimeError(f'No stable timing block for {name}')


def analyze(protocol, rows):
    ids = protocol['ids']
    gaps = {key: np.asarray([[r['records'][cid]['gap'][key] for cid in ids] for r in rows])
            for key in protocol['budgets']}
    target_arrays = np.asarray([[[t['seconds'] for t in r['records'][cid]['targets'].values()]
                                 for cid in ids] for r in rows])
    hits = np.asarray([[[t['hit'] for t in r['records'][cid]['targets'].values()]
                        for cid in ids] for r in rows])
    measured = np.stack((gaps['5.09s'], target_arrays.mean(2)), axis=2)
    means = measured.mean(0)
    low = np.asarray(protocol['reference']['low'])
    span = np.asarray(protocol['reference']['span'])
    rng = np.random.default_rng(1552611555)
    groups = [np.asarray([i for i, r in enumerate(rows) if r['case']['dist'] == dist])
              for dist in search.old.roco.old.DISTS]
    assert all(len(group) == REPEATS for group in groups)
    draws = np.concatenate([rng.choice(group, (10000, REPEATS)) for group in groups], axis=1)
    boots = measured[draws].mean(1)
    reference = [ids.index(cid) for cid in protocol['references']]

    def ci(values):
        return np.quantile(values, [.025, .975]).tolist()

    def hv(points, columns):
        return pilot.hypervolume(points[columns], low, span)

    reference_hv = hv(means, reference)
    reference_samples = np.asarray([hv(row, reference) for row in boots])
    comparisons, checkpoint_stats = {}, {}
    for turn in ('12', '24'):
        effects = {}
        comparisons[turn] = {}
        for batch, checkpoints in protocol['batches'].items():
            batch_result, samples = {}, {}
            for arm, nominees in checkpoints[turn].items():
                cols = sorted(set(reference + [ids.index(cid) for cid in nominees]))
                samples[arm] = np.asarray([hv(row, cols) for row in boots]) - reference_samples
                batch_result[arm] = {'nominees': nominees, 'gain_over_references': hv(means, cols) - reference_hv,
                                      'ci95': ci(samples[arm])}
            a, b = batch_result['MEOH'], batch_result['PARETO']
            effects[batch] = samples['MEOH'] - samples['PARETO']
            batch_result['meoh_minus_pareto'] = {'difference': a['gain_over_references'] - b['gain_over_references'],
                                                 'ci95': ci(effects[batch])}
            comparisons[turn][batch] = batch_result
        differences = [b['meoh_minus_pareto']['difference'] for b in comparisons[turn].values()]
        average_ci = ci(np.mean(list(effects.values()), axis=0))
        positive = sum(d > 1e-12 for d in differences)
        checkpoint_stats[turn] = {'difference': float(np.mean(differences)), 'ci95': average_ci,
                                  'positive_batches': int(positive), 'signal': positive >= 2 and average_ci[0] > 0}

    def contrast(a, b):
        i, j = ids.index(a), ids.index(b)
        samples_gap = boots[:, i, 0] - boots[:, j, 0]
        samples_time = boots[:, i, 1] / boots[:, j, 1]
        return {'gap_delta_pp': float(means[i, 0] - means[j, 0]), 'gap_ci95': ci(samples_gap),
                'speed_ratio': float(means[i, 1] / means[j, 1]), 'speed_ci95': ci(samples_time),
                'gap_upper_adjusted': float(np.quantile(samples_gap, 1 - .05 / 9)),
                'speed_upper_adjusted': float(np.quantile(samples_time, 1 - .05 / 9)),
                'hit_delta_count': int(hits[:, i].sum()) - int(hits[:, j].sum())}

    quality_ref = {cid: contrast(QUALITY, cid) for cid in protocol['references']}
    speed_ref = {cid: contrast(SPEED, cid) for cid in protocol['references']}
    quality_signal = all(r['gap_delta_pp'] <= -.25 and r['gap_upper_adjusted'] < 0 for r in quality_ref.values())
    speed_signal = all(r['speed_ratio'] <= .9 and r['speed_upper_adjusted'] < 1 and r['gap_upper_adjusted'] <= .25
                       and r['hit_delta_count'] >= 0 for r in speed_ref.values())
    direct = contrast(SPEED, QUALITY)
    endpoint = {'quality_vs_references': quality_ref, 'speed_vs_references': speed_ref,
                'speed_vs_quality': direct, 'quality_signal': quality_signal, 'speed_signal': speed_signal,
                'pairwise_tradeoff': direct['gap_ci95'][0] > 0 and direct['speed_ci95'][1] < 1}
    overall = {
        cid: {'gap_by_budget': {k: float(v[:, i].mean()) for k, v in gaps.items()},
              'time_to_quality_seconds': float(means[i, 1]), 'hits_total': int(hits[:, i].sum()),
              'targets_total': len(rows) * len(protocol['quality_targets']),
              'seconds12': float(np.mean([r['records'][cid]['seconds12'] for r in rows]))}
        for i, cid in enumerate(ids)
    }
    write(OUT / 'summary.json', {'instances': len(rows), 'profiles': len(ids), 'api_calls': 0,
                                 'measurements': len(rows) * len(ids), 'reference_hv': reference_hv,
                                 'checkpoints': checkpoint_stats, 'batches': comparisons,
                                 'endpoints': endpoint, 'overall': overall})
    write(OUT / 'state.json', {'status': 'completed', 'done': len(rows), 'total': len(rows)})
    print('Calibrated independent holdout complete', flush=True)


def run():
    protocol = prepare()
    engine.source = search.source
    solve, aco = search.old.roco.old.fd.fc.setup()
    models = {cid: engine.model(cid) for cid in [*protocol['ids'], 'B0']}
    solve(np.random.default_rng(76).random((40, 2)), 76, models['B0'], aco, max_iterations=2)
    rows = []
    with np.load(DATA) as data:
        for case in protocol['cases']:
            rows.append(measure(case, data[case['id']], models, protocol, solve, aco))
            write(OUT / 'state.json', {'status': 'running', 'done': len(rows), 'total': len(protocol['cases'])})
            print(f'{case["id"]}: {len(rows)}/{len(protocol["cases"])} saved', flush=True)
    analyze(protocol, rows)


if __name__ == '__main__':
    run()
