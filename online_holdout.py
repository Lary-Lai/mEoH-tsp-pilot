"""Independent TSP400 evaluation of nominees frozen after equal-budget search."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import online_search as search
import numpy as np

pilot, timing = search.pilot, search.timing
read, write, sha = search.read, search.write, search.sha
OUT = HERE / 'runs' / 'online_holdout01'
DATA = OUT / 'datasets' / 'cases.npz'
PLAN = OUT / 'protocol.json'
REPEATS = 4


def prepare():
    for folder in (OUT / 'raw', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        plan = read(PLAN)
        timing.verify(plan)
        return plan
    search_plan = search.OUT / 'protocol.json'
    timing.verify(read(search_plan))
    completed = read(search.OUT / 'checkpoints/state.json')
    assert completed == {'status': 'completed', 'responses': 108}
    frozen_path = search.OUT / 'frozen_nominees.json'
    frozen = read(frozen_path)
    ids = list(frozen['candidate_sha256'])
    assert len(ids) == 22
    for cid, digest in frozen['candidate_sha256'].items():
        assert sha(search.source(cid)) == digest, cid
    cases = timing.datasets(DATA, {'holdout': REPEATS}, 5026113000)['holdout']
    earlier_sets = [search.OUT / 'datasets/search.npz', HERE / 'runs/pilot01/datasets/cases.npz']
    with np.load(DATA) as archive:
        new = {item.tobytes() for item in archive.values()}
    for path in earlier_sets:
        with np.load(path) as archive:
            assert not new & {item.tobytes() for item in archive.values()}
    # Use solver seeds independent of all previous runs and unrelated to the instance seed.
    for i, case in enumerate(cases):
        case['seed'] = 1512611000 + i
    reports = [search.OUT / 'reports' / f'{batch}.json' for batch in frozen['batches']]
    dev_points = []
    for report in reports:
        for arm in read(report).values():
            dev_points.extend((row['gap'], row['seconds']) for row in arm['evaluations'])
    objectives = np.array(dev_points)
    paths = [Path(__file__), search_plan, frozen_path, DATA, *earlier_sets, *reports,
             *(search.source(cid) for cid in ids)]
    paths.extend(Path(p) for p in read(search_plan)['files'])
    plan = {
        'ids': ids, 'cases': cases, 'batches': frozen['batches'], 'references': frozen['references'],
        'api_calls': 0, 'budgets': pilot.CAPS,
        'objective': 'B0@40-normalized gap at 5.09 seconds and elapsed seconds through iteration 12; minimize both.',
        'timing': 'Single thread; random order per instance, retry the entire instance if load check fails or DD2 intervenes.',
        'normalization_low': objectives.min(0).tolist(),
        'normalization_span': np.maximum(np.ptp(objectives, axis=0), 1e-12).tolist(),
        'hv_reference_normalized': [1.5, 1.5],
        'primary': 'MEoH minus Pareto gain over the pooled strong references. Equal-weight mean over three fixed search batches. Require positive point difference in >=2/3 and paired 95% interval lower >0.',
        'secondary': 'Each arm versus common references; MEoH vs SO; nominee-only fronts and matched-time point gaps. Descriptive intervals.',
        'resampling': 'Paired bootstrap within four distributions, 10000 draws. Search batches are held fixed.',
        'files': {str(path): sha(path) for path in paths},
    }
    write(PLAN, plan)
    return plan


def analyze(plan, rows):
    ids = plan['ids']
    measured = pilot.points(rows, ids)
    means = measured.mean(axis=0)
    lo, span = np.array(plan['normalization_low']), np.array(plan['normalization_span'])
    ref_columns = [ids.index(cid) for cid in plan['references']]
    rng = np.random.default_rng(5126113000)
    indices = np.concatenate([rng.integers(k, k + REPEATS, (10000, REPEATS))
                              for k in range(0, len(rows), REPEATS)], axis=1)
    boot = measured[indices].mean(axis=1)

    def hv(matrix, columns):
        return pilot.hypervolume(matrix[columns], lo, span)

    def interval(samples):
        return np.quantile(samples, [.025, .975]).tolist()

    ref_hv = hv(means, ref_columns)
    ref_boot = np.array([hv(x, ref_columns) for x in boot])
    overall = {
        cid: {'seconds12': float(means[i, 1]),
              'gap_by_budget': {key: float(np.mean([row['records'][cid]['gap'][key] for row in rows]))
                                for key in plan['budgets']}} for i, cid in enumerate(ids)
    }
    batch_result, gain_samples, diff_samples = {}, [], []
    for name, groups in plan['batches'].items():
        report, boot_by_arm = {}, {}
        for arm, nominees in groups.items():
            cols = [ids.index(cid) for cid in nominees]
            combined = sorted(set(ref_columns + cols))
            gain = hv(means, combined) - ref_hv
            samples = np.array([hv(x, combined) for x in boot]) - ref_boot
            boot_by_arm[arm] = samples
            report[arm] = {'nominees': nominees, 'nominees_hv': hv(means, cols),
                           'gain_over_strong_hv': gain, 'gain_ci95': interval(samples)}
            for budget in plan['budgets']:
                ref = min(overall[cid]['gap_by_budget'][budget] for cid in plan['references'])
                best = min(nominees, key=lambda cid: overall[cid]['gap_by_budget'][budget], default=None)
                report[arm].setdefault('best_by_budget', {})[budget] = {
                    'candidate': best, 'gap_difference_pp_vs_best_reference': (
                        overall[best]['gap_by_budget'][budget] - ref if best else None)}
        gain_samples.append(boot_by_arm)
        diff = boot_by_arm['MEOH'] - boot_by_arm['PARETO']
        diff_samples.append(diff)
        report['meoh_minus_pareto'] = {
            'difference': report['MEOH']['gain_over_strong_hv'] - report['PARETO']['gain_over_strong_hv'],
            'ci95': interval(diff)}
        batch_result[name] = report
    ci = interval(np.mean(diff_samples, axis=0))
    positive = sum(r['meoh_minus_pareto']['difference'] > 1e-12 for r in batch_result.values())
    reference_comparison = {
        arm: {'mean_gain': float(np.mean([r[arm]['gain_over_strong_hv'] for r in batch_result.values()])),
              'ci95': interval(np.mean([r[arm] for r in gain_samples], axis=0))}
        for arm in search.ARMS}
    aggregate = {'difference': float(np.mean([r['meoh_minus_pareto']['difference']
                                              for r in batch_result.values()])),
                 'ci95': ci, 'positive_batches': positive, 'prespecified_signal': positive >= 2 and ci[0] > 0}
    write(OUT / 'summary.json', {
        'instances': len(rows), 'profiles': len(ids), 'api_calls': 0,
        'reference_hv': ref_hv, 'overall': overall, 'batches': batch_result,
        'meoh_minus_pareto': aggregate, 'gain_over_strong': reference_comparison,
        'meoh_minus_so_ci95': interval(np.mean([r['MEOH'] - r['SO'] for r in gain_samples], axis=0)),
    })
    print('Independent three-arm comparison complete', flush=True)


def run():
    plan = prepare()
    pilot.OUT = OUT
    search.engine.source = search.source
    if sys.argv[1:] == ['analyze']:
        rows = [read(OUT / 'raw' / f'{case["id"]}.json') for case in plan['cases']]
    else:
        solve, aco = search.roco.old.fd.fc.setup()
        warm = np.random.default_rng(66).random((40, 2))
        solve(warm, 66, search.engine.model('B0'), aco, max_iterations=2)
        with np.load(DATA, allow_pickle=False) as arrays:
            rows = pilot.evaluate(plan['cases'], plan['ids'], arrays, solve, aco)
    analyze(plan, rows)


if __name__ == '__main__':
    run()
