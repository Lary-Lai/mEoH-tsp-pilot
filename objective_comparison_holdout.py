"""Independently test the effect of including speed in EoH selection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import objective_comparison_search as formal
import numpy as np

search, holdout, engine = formal.search, formal.holdout, formal.engine
read, write, sha = formal.read, formal.write, formal.sha
OUT = HERE / 'runs/objective_comparison_holdout01'
PLAN = OUT / 'protocol.json'


def prepare():
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        plan = read(PLAN)
        search.old.timing.verify(plan)
        return plan
    original = read(formal.PLAN)
    search.old.timing.verify(original)
    state = read(formal.OUT / 'state.json')
    assert state == {'status': 'search_completed', 'batches': 4}
    frozen_path = formal.OUT / 'frozen_nominees.json'
    frozen = read(frozen_path)
    for cid, digest in frozen['sha256'].items():
        assert sha(formal.source(cid)) == digest, cid
    budget = original['evaluation_budget_per_arm_per_seed']
    assert budget == 24
    completed = read(formal.OUT / 'search_summary.json')['batches']
    instances = []
    for case in original['cases']['test']:
        item = {**case, 'blocks': [{'id': f'{case["id"]}_seed{i + 1}', 'dist': case['dist'], 'seed': seed}
                                   for i, seed in enumerate(case['solver_seeds'])]}
        instances.append(item)
    budget_complete = [batch for batch, values in completed.items()
                       if all(values[a] == budget for a in ('SO', 'PARETO'))]
    paths = [Path(__file__), formal.PLAN, frozen_path, formal.OUT / 'search_summary.json',
             *(Path(p) for p in original['files']), *(formal.source(cid) for cid in frozen['sha256'])]
    protocol = {**frozen, 'ids': list(frozen['sha256']), 'instances': instances,
                'quality_targets': original['quality_targets'], 'budgets': original['budgets'],
                'max_evaluations': budget, 'paired_batches_complete': budget_complete, 'api_calls': 0,
                'primary': original['primary'],
                'comparison': 'Average equally over complete paired search seeds. Incomplete pairs are recorded and disable the prespecified 4-seed gate. Use paired stratified bootstrap over instances with search seeds fixed.',
                'files': {str(p): sha(p) for p in paths}}
    write(PLAN, protocol)
    return protocol


def measure(case, points, models, protocol, solve, aco):
    path = OUT / 'raw' / f'{case["id"]}_reference.json'
    if not path.exists():
        if holdout.stopped():
            raise SystemExit(2)
        seed = case['seed']
        level, = protocol['quality_targets']
        base = solve(points, seed, models['B0'], aco, max_iterations=40)['fixed']['40']['objective']
        reference = solve(points, seed + 91373, models['SO_05'], aco, max_iterations=level)['trace']
        write(path, {'baseline': base, 'targets': {str(level): reference[level - 1]['objective']}})
    return holdout.measure(case, points, models, protocol, solve, aco)


def analyze(plan, rows):
    ids = plan['ids']
    instances = plan['instances']
    n = len(instances)
    level = str(plan['quality_targets'][0])

    def data(extract):
        out = np.asarray([[extract(r['records'][cid]) for cid in ids] for r in rows])
        return out.reshape(n, 2, len(ids)).mean(axis=1)

    gaps = {cap: data(lambda r: r['gap'][cap]) for cap in plan['budgets']}
    speed = data(lambda r: r['targets'][level]['seconds'])
    rates = data(lambda r: r['targets'][level]['hit'])
    objectives = np.stack((gaps['2s'], speed), axis=2)
    means = objectives.mean(axis=0)
    groups = [[i for i, case in enumerate(instances) if case['dist'] == dist]
              for dist in search.old.roco.old.DISTS]
    assert all(len(group) == 6 for group in groups)
    rng = np.random.default_rng(1602631234)
    draws = np.concatenate([rng.choice(group, (10000, len(group))) for group in groups], axis=1)
    weights = np.stack([(draws == i).mean(axis=1) for i in range(n)], axis=1)
    boots = (weights @ objectives.reshape(n, len(ids) * 2)).reshape(len(weights), len(ids), 2)
    index = {cid: i for i, cid in enumerate(ids)}
    controls = [index[cid] for cid in plan['references']]
    low, span = np.asarray(plan['normalization']['low']), np.asarray(plan['normalization']['span'])

    def volume(matrix, cols):
        return search.pilot.hypervolume(matrix[cols], low, span)

    def volume_samples(cols):
        return np.asarray([volume(m, cols) for m in boots])

    def interval(x):
        return np.quantile(x, [.025, .975]).tolist()

    reference_score, reference_samples = volume(means, controls), volume_samples(controls)
    reference_gap = {cap: min(matrix[:, controls].mean(0)) for cap, matrix in gaps.items()}
    ref_speed = min(speed[:, controls].mean(0))
    result, comparisons = {}, {}
    for point in ('12', '24'):
        result[point] = {}
        effects = {'SO': [], 'PLAIN': []}
        for batch, groups in plan['batches'].items():
            section, samples_by_arm = {}, {}
            for arm, checkpoints in groups.items():
                if point not in checkpoints:
                    continue
                nominees = checkpoints[point]
                cols = [index[cid] for cid in nominees]
                combined = sorted(set(controls + cols))
                gain = volume(means, combined) - reference_score
                samples = volume_samples(combined) - reference_samples
                samples_by_arm[arm] = samples
                section[arm] = {'nominees': nominees, 'hv_gain': gain, 'ci95': interval(samples),
                                'best_mean_gap_vs_reference_pp': {
                                    cap: float(min(matrix[:, cols].mean(0)) - reference_gap[cap])
                                    for cap, matrix in gaps.items()} if cols else {},
                                'fastest_mean_time_ratio': float(min(speed[:, cols].mean(0)) / ref_speed) if cols else None}
            for control in ('SO', 'PLAIN'):
                if 'PARETO' not in section or control not in section:
                    continue
                delta = section['PARETO']['hv_gain'] - section[control]['hv_gain']
                samples = samples_by_arm['PARETO'] - samples_by_arm[control]
                effects[control].append((float(delta), samples))
                section[f'pareto_minus_{control.lower()}'] = {'difference': float(delta), 'ci95': interval(samples)}
            result[point][batch] = section
        comparisons[point] = {}
        for control, pairs in effects.items():
            if pairs:
                values = [x[0] for x in pairs]
                comparisons[point][control] = {'mean_difference': float(np.mean(values)),
                                                'positive_pairs': sum(x > 1e-12 for x in values), 'pairs': len(values),
                                                'ci95': interval(np.mean([x[1] for x in pairs], axis=0))}
    main = comparisons['24'].get('SO')
    primary_pass = bool(main and main['pairs'] == 4 and main['positive_pairs'] >= 3
                        and main['ci95'][0] > 0 and len(plan['paired_batches_complete']) == 4)
    overall = {cid: {'gap': {cap: float(matrix[:, i].mean()) for cap, matrix in gaps.items()},
                     'time_to_target': float(speed[:, i].mean()), 'hit_rate': float(rates[:, i].mean())}
               for i, cid in enumerate(ids)}
    report = {'api_calls': 0, 'test_instances': n, 'profiles': len(ids),
              'timed_measurements': len(rows) * len(ids), 'reference_hv': reference_score,
              'paired_batches_complete': plan['paired_batches_complete'], 'primary_pass': primary_pass,
              'comparisons': comparisons, 'by_batch': result, 'overall': overall}
    write(OUT / 'summary.json', report)
    write(OUT / 'state.json', {'status': 'completed', 'blocks_done': len(rows)})
    print('Independent objective comparison complete', flush=True)


def run():
    protocol = prepare()
    engine.source = formal.source
    holdout.OUT = OUT
    blocks = [block for case in protocol['instances'] for block in case['blocks']]
    if sys.argv[1:] == ['analyze']:
        rows = [read(OUT / 'raw' / f'{block["id"]}.json') for block in blocks]
    else:
        solve, aco = search.old.roco.old.fd.fc.setup()
        models = {cid: engine.model(cid) for cid in [*protocol['ids'], 'SO_05', 'B0']}
        solve(np.random.default_rng(85).random((40, 2)), 85, models['B0'], aco, max_iterations=2)
        rows = []
        with np.load(formal.DATA) as data:
            for i, case in enumerate(protocol['instances'], 1):
                for block in case['blocks']:
                    rows.append(measure(block, data[case['id']], models, protocol, solve, aco))
                    write(OUT / 'state.json', {'status': 'running', 'blocks_done': len(rows),
                                              'blocks_total': len(blocks)})
                print(f'Holdout {i}/{len(protocol["instances"])} saved', flush=True)
    assert all(row['valid'] for row in rows)
    analyze(protocol, rows)


if __name__ == '__main__':
    run()
