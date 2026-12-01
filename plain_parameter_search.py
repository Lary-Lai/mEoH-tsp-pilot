"""Compare ordinary parameter search with the frozen C3_MEOH_15 configuration."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adaptive_distance_factorial as factorial
import numpy as np

holdout, search, engine = factorial.holdout, factorial.search, factorial.engine
read, write, sha = factorial.read, factorial.write, factorial.sha
OUT = HERE / 'runs/plain_parameter_search01'
DATA = OUT / 'datasets/cases.npz'
PLAN = OUT / 'protocol.json'
CONTROL = 'seed_adaptive_distance'
CHAMPION = 'C3_MEOH_15'
SEARCH_SEEDS = [1592611011, 1592611012, 1592611013]
PROPOSALS = 12
HOLDOUT_PER_DIST = 4
HOLDOUT_SOLVER_SEEDS = 2
BOUNDS = {'mix': [.10, .40], 'rank_power': [.8, 1.4], 'density_power': [.7, 1.3], 'k': [3, 9]}
GAP_MARGIN = .25
TIME_MARGIN = .10
HIT_MARGIN = .05


def source(cid):
    if cid.startswith('TUNE_'):
        return OUT / 'candidates' / f'{cid}.json'
    return search.source(cid)


def sample(seed, base):
    rng = np.random.default_rng(seed)
    values = {}
    for name, (low, high) in BOUNDS.items():
        fractions = (rng.permutation(PROPOSALS) + rng.random(PROPOSALS)) / PROPOSALS
        values[name] = (low + np.floor(fractions * (high - low + 1))).astype(int).tolist() if name == 'k' else (
            low + fractions * (high - low)).tolist()
    return [engine.normalize({**base, **{key: v[i] for key, v in values.items()}})
            for i in range(PROPOSALS)]


def prepare():
    for folder in (OUT / 'raw', OUT / 'candidates', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        protocol = read(PLAN)
        search.old.timing.verify(protocol)
        return protocol
    earlier = read(factorial.PLAN)
    search.old.timing.verify(earlier)
    assert read(factorial.OUT / 'state.json')['status'] == 'completed'
    old, champion = read(search.source(CONTROL)), read(search.source(CHAMPION))
    assert old['style'] == champion['style'] == 'adaptive_distance'
    groups, configurations = {}, []
    for i, seed in enumerate(SEARCH_SEEDS, 1):
        ids = []
        for j, params in enumerate(sample(seed, old), 1):
            assert params not in (old, champion) and params not in configurations
            configurations.append(params)
            cid = f'TUNE_{i}_{j:02d}'
            ids.append(cid)
            write(source(cid), params)
        groups[f'run{i}'] = {'seed': seed, 'ids': ids}

    cases = search.old.timing.datasets(DATA, {'dev': 1, 'test': HOLDOUT_PER_DIST}, 5726113000)
    with np.load(DATA) as fresh:
        fingerprints = {x.tobytes() for x in fresh.values()}
        assert len(fingerprints) == 20
    for prior in HERE.glob('runs/*/datasets/*.npz'):
        if prior != DATA:
            with np.load(prior) as archive:
                assert not fingerprints & {x.tobytes() for x in archive.values()}, prior
    for i, instance in enumerate(cases['test']):
        instance['blocks'] = [{'id': f'{instance["id"]}_seed{j + 1}', 'dist': instance['dist'],
                               'seed': 1592620000 + 29 * i + j} for j in range(HOLDOUT_SOLVER_SEEDS)]
    paths = [Path(__file__), factorial.PLAN, DATA, *(Path(p) for p in earlier['files']),
             *(source(cid) for group in groups.values() for cid in group['ids'])]
    protocol = {
        'api_calls': 0, 'search_groups': groups, 'cases': cases, 'budgets': earlier['budgets'],
        'quality_targets': [12, 24], 'search_bounds': BOUNDS, 'common_start': CONTROL, 'external_reference': CHAMPION,
        'search': 'Three independent Latin-hypercube draws of 12 configs in the same bounded 4D region around the shared start. The external reference is evaluated only on holdout. The 4 search instances are shared across search seeds.',
        'nomination': 'Per seed freeze lowest mean 2s gap, plus fastest early-target candidate whose 5.09s mean gap is within 0.25 pp of the starting control. Remove duplicate nominations.',
        'match': 'All three adjusted upper bounds versus C3_MEOH_15 must pass: gap loss <=0.25 pp at 2s and 5.09s, time ratio <=1.10. Observed early-target hit loss cannot exceed 5 pp.',
        'statistics': 'Average two solver seeds per instance; 20000 paired bootstrap draws stratified by distribution. One-sided Bonferroni upper bounds across the three metrics and all frozen tuning nominees.',
        'files': {str(path): sha(path) for path in paths},
    }
    write(PLAN, protocol)
    return protocol


def mean_gap(row, budget):
    return float(np.mean([r['gap'][budget] for r in row]))


def mean_time(row):
    return float(np.mean([t['seconds'] for r in row for t in r['targets'].values()]))


def nominate(protocol, rows):
    def records(cid):
        return [row['records'][cid] for row in rows]

    limit = mean_gap(records(CONTROL), '5.09s') + GAP_MARGIN
    groups, stats = {}, {}
    for name, group in protocol['search_groups'].items():
        metrics = {}
        for cid in group['ids']:
            parts = records(cid)
            metrics[cid] = {'gap_2s': mean_gap(parts, '2s'), 'gap_5_09s': mean_gap(parts, '5.09s'),
                            'time': mean_time(parts)}
        quality = min(metrics, key=lambda cid: (metrics[cid]['gap_2s'], cid))
        eligible = [cid for cid, row in metrics.items() if row['gap_5_09s'] <= limit]
        speed = min(eligible, key=lambda cid: (metrics[cid]['time'], cid), default=None)
        groups[name] = {'quality': quality, 'speed': speed,
                        'ids': list(dict.fromkeys(cid for cid in (quality, speed) if cid is not None))}
        stats[name] = metrics
    frozen_ids = set([CONTROL, CHAMPION]) | {cid for group in groups.values() for cid in group['ids']}
    frozen = {'groups': groups, 'ids': sorted(frozen_ids), 'sha256': {cid: sha(source(cid)) for cid in sorted(frozen_ids)}}
    write(OUT / 'development_summary.json', {'groups': stats, 'speed_quality_limit': limit})
    path = OUT / 'frozen_nominees.json'
    if path.exists():
        assert read(path) == frozen
    else:
        write(path, frozen)
    return frozen


def analyze(protocol, frozen, rows):
    cases = protocol['cases']['test']
    ids = frozen['ids']
    n, k = len(cases), HOLDOUT_SOLVER_SEEDS

    def metric(extract):
        return np.asarray([[extract(row['records'][cid]) for row in rows] for cid in ids]).reshape(len(ids), n, k)

    gaps = {cap: metric(lambda r: r['gap'][cap]).mean(2) for cap in protocol['budgets']}
    work = metric(lambda r: np.mean([t['seconds'] for t in r['targets'].values()])).mean(2)
    hits = metric(lambda r: sum(t['hit'] for t in r['targets'].values())).sum(axis=(1, 2))
    rng = np.random.default_rng(1592611999)
    strata = [[i for i, case in enumerate(cases) if case['dist'] == dist] for dist in search.old.roco.old.DISTS]
    assert all(len(group) == HOLDOUT_PER_DIST for group in strata)
    draws = np.concatenate([rng.choice(group, (20000, HOLDOUT_PER_DIST)) for group in strata], axis=1)
    target_total = n * k * len(protocol['quality_targets'])
    nominees = [cid for cid in ids if cid.startswith('TUNE_')]
    quantile = 1 - .05 / (3 * len(nominees))
    comparisons = {}
    j = ids.index(CHAMPION)
    for cid in nominees:
        i = ids.index(cid)
        comparisons[cid] = {}
        for cap, values in gaps.items():
            diff = values[i] - values[j]
            bootstrap = diff[draws].mean(axis=1)
            comparisons[cid][cap] = {'gap_difference_pp': float(diff.mean()),
                                      'ci95': np.quantile(bootstrap, [.025, .975]).tolist(),
                                      'adjusted_upper': float(np.quantile(bootstrap, quantile))}
        boot_time = work[i][draws].mean(axis=1) / work[j][draws].mean(axis=1)
        diff_hits = int(hits[i] - hits[j])
        comparisons[cid]['time'] = {'ratio': float(work[i].mean() / work[j].mean()),
                                    'ci95': np.quantile(boot_time, [.025, .975]).tolist(),
                                    'adjusted_upper': float(np.quantile(boot_time, quantile)), 'hit_delta': diff_hits}
        info = comparisons[cid]
        info['matches'] = (all(info[cap]['adjusted_upper'] <= GAP_MARGIN for cap in ('2s', '5.09s'))
                           and info['time']['adjusted_upper'] <= 1 + TIME_MARGIN
                           and diff_hits / target_total >= -HIT_MARGIN)
    overall = {cid: {'gap': {cap: float(m[i].mean()) for cap, m in gaps.items()},
                     'time': float(work[i].mean()), 'hits': int(hits[i]), 'total_targets': target_total}
               for i, cid in enumerate(ids)}
    matches = {name: [cid for cid in group['ids'] if comparisons[cid]['matches']]
               for name, group in frozen['groups'].items()}
    write(OUT / 'summary.json', {'api_calls': 0, 'configurations_searched': len(SEARCH_SEEDS) * PROPOSALS,
                                 'development_instances': len(protocol['cases']['dev']), 'holdout_instances': n,
                                 'seeds_per_holdout_instance': k, 'holdout_measurements': len(rows) * len(ids),
                                 'overall': overall, 'vs_c3_meoh_15': comparisons, 'matching_by_search_seed': matches,
                                 'matching_seeds': sum(bool(ids) for ids in matches.values())})
    write(OUT / 'state.json', {'status': 'completed', 'holdout_blocks_done': len(rows)})
    print('Ordinary parameter search and independent validation complete', flush=True)


def run():
    protocol = prepare()
    holdout.OUT = OUT
    engine.source = source
    solve, aco = search.old.roco.old.fd.fc.setup()
    ids = [CONTROL, CHAMPION, *(cid for group in protocol['search_groups'].values() for cid in group['ids'])]
    models = {cid: engine.model(cid) for cid in [*ids, 'B0']}
    solve(np.random.default_rng(82).random((40, 2)), 82, models['B0'], aco, max_iterations=2)
    dev_plan = {**protocol, 'ids': [cid for cid in ids if cid != CHAMPION]}
    with np.load(DATA) as arrays:
        dev = []
        for case in protocol['cases']['dev']:
            dev.append(holdout.measure(case, arrays[case['id']], models, dev_plan, solve, aco))
            print(f'Development {len(dev)}/4 saved', flush=True)
        frozen = nominate(protocol, dev)
        for cid, digest in frozen['sha256'].items():
            assert sha(source(cid)) == digest, cid
        print(f'Frozen: {frozen["groups"]}', flush=True)
        test_plan = {**protocol, 'ids': frozen['ids']}
        rows = []
        for i, case in enumerate(protocol['cases']['test'], 1):
            for block in case['blocks']:
                rows.append(holdout.measure(block, arrays[case['id']], models, test_plan, solve, aco))
                write(OUT / 'state.json', {'status': 'running', 'holdout_blocks_done': len(rows)})
            print(f'Holdout {i}/{len(protocol["cases"]["test"])} saved', flush=True)
    analyze(protocol, frozen, rows)


if __name__ == '__main__':
    run()
