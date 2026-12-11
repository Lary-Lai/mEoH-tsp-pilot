"""Fresh zero-API paired confirmation: adaptive seed versus C3_MEOH_15."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain_parameter_search as search
import numpy as np

holdout, engine = search.holdout, search.engine
read, write, sha = search.read, search.write, search.sha
OUT = HERE / 'runs/independent_pair_verify01'
DATA, PLAN = OUT / 'datasets/cases.npz', OUT / 'protocol.json'
IDS = ['seed_adaptive_distance', 'C3_MEOH_15']
REPEATS, SEEDS = 4, 2
GAP_MARGIN, TIME_MARGIN, HIT_MARGIN = .25, .10, .05


def prepare():
    for folder in (OUT / 'raw', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        protocol = read(PLAN)
        search.search.old.timing.verify(protocol)
        return protocol
    earlier = read(search.PLAN)
    search.search.old.timing.verify(earlier)
    assert read(search.OUT / 'state.json')['status'] == 'completed'
    cases = search.search.old.timing.datasets(DATA, {'verify': REPEATS}, 5926113000)['verify']
    with np.load(DATA) as fresh:
        fingerprints = {array.tobytes() for array in fresh.values()}
        assert len(fingerprints) == 16
    for archive in HERE.glob('runs/*/datasets/*.npz'):
        if archive != DATA:
            with np.load(archive) as old:
                assert not fingerprints & {array.tobytes() for array in old.values()}, archive
    for i, case in enumerate(cases):
        case['blocks'] = [{'id': f'{case["id"]}_seed{j + 1}', 'dist': case['dist'],
                           'seed': 1592622000 + 31 * i + j} for j in range(SEEDS)]
    paths = [Path(__file__), search.PLAN, DATA, *(Path(p) for p in earlier['files']),
             *(search.search.source(cid) for cid in IDS)]
    protocol = {
        'api_calls': 0, 'ids': IDS, 'candidate': IDS[0], 'reference': IDS[1], 'instances': cases,
        'seeds_per_instance': SEEDS, 'budgets': earlier['budgets'], 'quality_targets': earlier['quality_targets'],
        'match': 'Match if both adjusted gap-loss upper bounds at 2s and 5.09s are <=0.25 pp, adjusted early-target time-ratio upper bound is <=1.10, and observed early-target hit loss is no more than 5 pp.',
        'statistics': 'Average common ACO seeds within each of four new instances per distribution. 20000 paired bootstrap draws stratified by distribution, one-sided Bonferroni upper bounds across 2s gap, 5.09s gap, and early target time.',
        'timing': 'One serial process. Preserve every invalid attempt. STOP or DD2 pauses timing before the next block.',
        'files': {str(path): sha(path) for path in paths},
    }
    write(PLAN, protocol)
    return protocol


def analyze(plan, rows):
    n = len(plan['instances'])
    def value(extract):
        return np.asarray([[extract(row['records'][cid]) for row in rows] for cid in IDS]).reshape(2, n, SEEDS)
    gaps = {cap: value(lambda r: r['gap'][cap]).mean(axis=2) for cap in plan['budgets']}
    times = value(lambda r: np.mean([t['seconds'] for t in r['targets'].values()])).mean(axis=2)
    hits = value(lambda r: sum(t['hit'] for t in r['targets'].values()))
    strata = {dist: np.asarray([i for i, case in enumerate(plan['instances']) if case['dist'] == dist])
              for dist in search.search.old.roco.old.DISTS}
    assert all(len(group) == REPEATS for group in strata.values())
    rng = np.random.default_rng(1592622555)
    draws = np.concatenate([rng.choice(group, (20000, REPEATS)) for group in strata.values()], axis=1)
    q = 1 - .05 / 3
    def gap_stat(matrix):
        diff = matrix[0] - matrix[1]
        samples = diff[draws].mean(axis=1)
        return {'difference_pp': float(diff.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
                'adjusted_upper': float(np.quantile(samples, q))}
    gap_stats = {cap: gap_stat(matrix) for cap, matrix in gaps.items()}
    ratio_samples = times[0][draws].mean(axis=1) / times[1][draws].mean(axis=1)
    target_total = n * SEEDS * len(plan['quality_targets'])
    time_stat = {'ratio': float(times[0].mean() / times[1].mean()),
                 'ci95': np.quantile(ratio_samples, [.025, .975]).tolist(),
                 'adjusted_upper': float(np.quantile(ratio_samples, q)),
                 'hit_delta': int(hits[0].sum() - hits[1].sum())}
    by_distribution = {}
    for dist, group in strata.items():
        by_distribution[dist] = {
            'instances': int(len(group)),
            'gap_difference_pp': {cap: float((matrix[0, group] - matrix[1, group]).mean()) for cap, matrix in gaps.items()},
            'time_ratio': float(times[0, group].mean() / times[1, group].mean()),
            'hit_delta': int(hits[0, group].sum() - hits[1, group].sum()),
        }
    overall = {cid: {'gap': {cap: float(matrix[i].mean()) for cap, matrix in gaps.items()},
                     'time': float(times[i].mean()), 'hits': int(hits[i].sum()), 'total_targets': target_total}
               for i, cid in enumerate(IDS)}
    match = (gap_stats['2s']['adjusted_upper'] <= GAP_MARGIN and gap_stats['5.09s']['adjusted_upper'] <= GAP_MARGIN
             and time_stat['adjusted_upper'] <= 1 + TIME_MARGIN and time_stat['hit_delta'] / target_total >= -HIT_MARGIN)
    write(OUT / 'summary.json', {'api_calls': 0, 'instances': n, 'seeds_per_instance': SEEDS,
                                 'profiles': len(IDS), 'timed_measurements': len(rows) * len(IDS),
                                 'overall': overall, 'vs_c3_meoh_15': {'gap': gap_stats, 'time': time_stat,
                                 'matches': match}, 'by_distribution': by_distribution})
    write(OUT / 'state.json', {'status': 'completed', 'instances_done': n, 'blocks_done': len(rows)})
    print('Independent paired verification complete', flush=True)


def run():
    plan = prepare()
    holdout.OUT = OUT
    engine.source = search.search.source
    solve, aco = search.search.old.roco.old.fd.fc.setup()
    models = {cid: engine.model(cid) for cid in [*IDS, 'B0']}
    solve(np.random.default_rng(83).random((40, 2)), 83, models['B0'], aco, max_iterations=2)
    rows = []
    with np.load(DATA) as data:
        for i, case in enumerate(plan['instances'], 1):
            for block in case['blocks']:
                rows.append(holdout.measure(block, data[case['id']], models, plan, solve, aco))
                write(OUT / 'state.json', {'status': 'running', 'instances_done': len(rows) // SEEDS,
                                           'blocks_done': len(rows), 'total_instances': len(plan['instances'])})
            print(f'{case["id"]}: {i}/{len(plan["instances"])} saved', flush=True)
    analyze(plan, rows)


if __name__ == '__main__':
    run()
