"""Independent confirmation of C3_MEOH_15 on new TSP400 instances."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrated_holdout as holdout
import numpy as np

search = holdout.search
engine = search.engine
read, write, sha = search.read, search.write, search.sha
OUT = HERE / 'runs/c3_meoh_15_confirm01'
DATA = OUT / 'datasets/cases.npz'
PLAN = OUT / 'protocol.json'
CANDIDATE = 'C3_MEOH_15'
REFERENCES = ['grid_05', 'seed_adaptive_distance', 'SO_05']
REPEATS = 8
SEEDS_PER_CASE = 2
QUALITY_MARGIN_PP = .25
MINIMUM_SPEED_GAIN = .10


def prepare():
    for folder in (OUT / 'raw', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        protocol = read(PLAN)
        search.old.timing.verify(protocol)
        return protocol
    earlier = HERE / 'runs/calibrated_holdout01'
    old_plan_path = earlier / 'protocol.json'
    old_plan = read(old_plan_path)
    search.old.timing.verify(old_plan)
    assert read(earlier / 'state.json')['status'] == 'completed'
    frozen = search.OUT / 'frozen_nominees.json'
    ids = [CANDIDATE, *REFERENCES]
    hashes = read(frozen)['candidate_sha256']
    for cid in ids:
        assert sha(search.source(cid)) == hashes[cid], cid
    cases = search.old.timing.datasets(DATA, {'confirm': REPEATS}, 5426113000)['confirm']
    with np.load(DATA) as archive:
        fresh = {array.tobytes() for array in archive.values()}
        assert len(fresh) == 32
    for archive in HERE.glob('runs/*/datasets/*.npz'):
        if archive != DATA:
            with np.load(archive) as previous:
                assert not fresh & {array.tobytes() for array in previous.values()}, archive
    instances = []
    for i, case in enumerate(cases):
        item = {'id': case['id'], 'dist': case['dist'], 'runs': []}
        for j in range(SEEDS_PER_CASE):
            item['runs'].append({'id': f'{case["id"]}_seed{j + 1}', 'dist': case['dist'],
                                 'seed': 1562611000 + 17 * i + j})
        instances.append(item)
    inputs = [Path(__file__), old_plan_path, frozen, DATA, *(Path(p) for p in old_plan['files']),
              *(search.source(cid) for cid in ids)]
    protocol = {
        'candidate': CANDIDATE, 'references': REFERENCES, 'ids': ids, 'instances': instances, 'api_calls': 0,
        'quality_targets': old_plan['quality_targets'], 'budgets': old_plan['budgets'],
        'normalization': 'Same seed B0 at iteration 40 per instance. Gap is relative to this reference length.',
        'quality_criterion': 'At 5.09 seconds: gap at least 0.25 pp better than every reference, with simultaneous one-sided upper bounds below zero.',
        'speed_criterion': 'Mean time to frozen targets at least 10% lower than every reference, speed upper bounds below one, gap upper bounds <=0.25 pp, and no fewer observed target hits.',
        'speed_scope': 'Two reference lengths from SO_05 at fixed iterations, separate solver seed, same thresholds for all four candidates. Misses charged the full 5.09 seconds.',
        'statistics': 'Average both seeds per instance, then paired bootstrap within each distribution. Use 20000 draws, one-sided upper bounds Bonferroni-adjusted across six gap/time comparisons. 2s and 3.5s gaps and breakdowns are descriptive.',
        'timing': old_plan['timing'], 'files': {str(p): sha(p) for p in inputs},
    }
    write(PLAN, protocol)
    return protocol


def analyze(plan, rows):
    ids = plan['ids']
    instances = plan['instances']
    n, k = len(instances), SEEDS_PER_CASE
    def matrix(extract):
        return np.asarray([[extract(run['records'][cid]) for run in rows] for cid in ids]).reshape(len(ids), n, k)

    gaps = {cap: matrix(lambda v: v['gap'][cap]).mean(axis=2) for cap in plan['budgets']}
    attained = matrix(lambda v: sum(t['hit'] for t in v['targets'].values()))
    work = matrix(lambda v: np.mean([t['seconds'] for t in v['targets'].values()])).mean(axis=2)
    rng = np.random.default_rng(1562611555)
    groups = {dist: np.asarray([i for i, case in enumerate(instances) if case['dist'] == dist])
              for dist in search.old.roco.old.DISTS}
    assert all(len(group) == REPEATS for group in groups.values())
    draws = np.concatenate([rng.choice(group, (20000, REPEATS)) for group in groups.values()], axis=1)
    upper_prob = 1 - .05 / (2 * len(REFERENCES))
    gap, work_means = gaps['5.09s'], work.mean(axis=1)

    def interval(samples):
        return np.quantile(samples, [.025, .975]).tolist()

    stats = {}
    for ref in REFERENCES:
        i = ids.index(ref)
        diff = gap[0] - gap[i]
        gap_boot = diff[draws].mean(axis=1)
        time_boot = work[0][draws].mean(axis=1) / work[i][draws].mean(axis=1)
        delta = float(diff.mean())
        ratio = float(work_means[0] / work_means[i])
        gap_upper, speed_upper = float(np.quantile(gap_boot, upper_prob)), float(np.quantile(time_boot, upper_prob))
        hit_delta = int(attained[0].sum()) - int(attained[i].sum())
        stats[ref] = {'gap_difference_pp': delta, 'gap_ci95': interval(gap_boot), 'gap_adjusted_upper': gap_upper,
                      'quality_wins_by_instance': int(np.sum(diff < 0)), 'speed_ratio': ratio,
                      'speed_ci95': interval(time_boot), 'speed_adjusted_upper': speed_upper,
                      'hit_difference': hit_delta,
                      'quality_confirmed': delta <= -QUALITY_MARGIN_PP and gap_upper < 0,
                      'speed_confirmed': ratio <= 1 - MINIMUM_SPEED_GAIN and speed_upper < 1
                      and gap_upper <= QUALITY_MARGIN_PP and hit_delta >= 0,
                      'by_distribution': {dist: {'gap_difference_pp': float(diff[group].mean()),
                                                 'speed_ratio': float(work[0, group].mean() / work[i, group].mean()),
                                                 'quality_wins': int(np.sum(diff[group] < 0))}
                                          for dist, group in groups.items()}}

    overall = {cid: {'mean_gap_by_budget': {cap: float(v[i].mean()) for cap, v in gaps.items()},
                     'mean_time_to_quality_seconds': float(work_means[i]),
                     'target_hits': int(attained[i].sum()), 'total_targets': n * k * len(plan['quality_targets'])}
               for i, cid in enumerate(ids)}
    write(OUT / 'summary.json', {'api_calls': 0, 'instances': n, 'seeds_per_instance': k,
                                 'profiles': len(ids), 'timed_measurements': len(rows) * len(ids),
                                 'overall': overall, 'vs_references': stats,
                                 'quality_confirmed': all(row['quality_confirmed'] for row in stats.values()),
                                 'speed_confirmed': all(row['speed_confirmed'] for row in stats.values())})
    write(OUT / 'state.json', {'status': 'completed', 'instances_done': n, 'blocks_done': len(rows)})
    print('C3_MEOH_15 confirmation complete', flush=True)


def run():
    protocol = prepare()
    holdout.OUT = OUT
    engine.source = search.source
    solve, aco = search.old.roco.old.fd.fc.setup()
    models = {cid: engine.model(cid) for cid in [*protocol['ids'], 'B0']}
    solve(np.random.default_rng(79).random((40, 2)), 79, models['B0'], aco, max_iterations=2)
    rows = []
    with np.load(DATA) as data:
        for i, instance in enumerate(protocol['instances'], 1):
            for case in instance['runs']:
                rows.append(holdout.measure(case, data[instance['id']], models, protocol, solve, aco))
                write(OUT / 'state.json', {'status': 'running', 'instances_done': len(rows) // SEEDS_PER_CASE,
                                          'blocks_done': len(rows), 'total_instances': len(protocol['instances'])})
            print(f'{instance["id"]}: {i}/{len(protocol["instances"])} saved', flush=True)
    analyze(protocol, rows)


if __name__ == '__main__':
    run()
