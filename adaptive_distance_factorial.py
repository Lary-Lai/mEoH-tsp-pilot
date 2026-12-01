"""Zero-API 2x2 test of the adaptive-distance structure and parameter set."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_c3_meoh_15 as confirm
import numpy as np

holdout, search, engine = confirm.holdout, confirm.search, confirm.engine
read, write, sha = confirm.read, confirm.write, confirm.sha
OUT = HERE / 'runs/adaptive_distance_factorial01'
DATA = OUT / 'datasets/cases.npz'
PLAN = OUT / 'protocol.json'
IDS = ['original_old', 'original_new', 'adaptive_old', 'adaptive_new']
REPEATS = 6
SEEDS = 2
LEVELS = [12, 24, 40]
WINDOWS = {'early': ['12', '24'], 'prior': ['24', '40']}


def source(cid):
    if cid in IDS:
        return OUT / 'candidates' / f'{cid}.json'
    return search.source(cid)


def prepare():
    for folder in (OUT / 'raw', OUT / 'candidates', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        plan = read(PLAN)
        search.old.timing.verify(plan)
        return plan
    earlier = read(confirm.PLAN)
    search.old.timing.verify(earlier)
    assert read(confirm.OUT / 'state.json')['status'] == 'completed'
    old = read(search.source('seed_adaptive_distance'))
    new = read(search.source(confirm.CANDIDATE))
    configurations = {
        'original_old': {**old, 'style': 'original'}, 'original_new': {**new, 'style': 'original'},
        'adaptive_old': old, 'adaptive_new': new,
    }
    for cid, params in configurations.items():
        assert params == engine.normalize(params)
        write(source(cid), params)
    assert sha(source('adaptive_new')) == sha(search.source(confirm.CANDIDATE))
    assert sha(source('adaptive_old')) == sha(search.source('seed_adaptive_distance'))

    cases = search.old.timing.datasets(DATA, {'factorial': REPEATS}, 5526113000)['factorial']
    with np.load(DATA) as fresh:
        fingerprints = {v.tobytes() for v in fresh.values()}
        assert len(fingerprints) == 24
    for earlier_data in HERE.glob('runs/*/datasets/*.npz'):
        if earlier_data != DATA:
            with np.load(earlier_data) as old_data:
                assert not fingerprints & {v.tobytes() for v in old_data.values()}, earlier_data
    for i, case in enumerate(cases):
        case['blocks'] = [{'id': f'{case["id"]}_seed{j + 1}', 'dist': case['dist'],
                           'seed': 1572611000 + 19 * i + j} for j in range(SEEDS)]
    files = [Path(__file__), confirm.PLAN, DATA, *(Path(p) for p in earlier['files']),
             *(source(cid) for cid in IDS)]
    plan = {
        'api_calls': 0, 'ids': IDS, 'instances': cases, 'seeds_per_instance': SEEDS,
        'budgets': earlier['budgets'], 'quality_targets': LEVELS, 'target_windows': WINDOWS,
        'design': 'Two styles x two parameter sets. adaptive_new is C3_MEOH_15 and adaptive_old is seed_adaptive_distance.',
        'quality': 'Confirm short-budget benefit if adaptive_new minus adaptive_old gap at 2s is <=-0.25 pp and adjusted upper <0. Record 3.5s and 5.09s.',
        'speed': 'Use mean wall time to SO_05 quality at iterations 12 and 24, with same independent reference seed and censoring at 5.09s. Need >=10% lower, adjusted ratio upper below 1, adjusted 5.09s gap upper <=0.25 pp, and no fewer hits. Iterations 24 and 40 reported separately for continuity.',
        'factorial_contrasts': 'At 2s: average style effect, average parameter effect, and difference in parameter effects between styles. Also report all three across other budgets and early target time.',
        'intervals': 'Paired stratified bootstrap after averaging seeds within each instance, 20000 draws. Use Bonferroni upper bounds across the 2s gap, 5.09s gap, and early time ratio for endpoint checks. Factorial contrasts at 2s use separate simultaneous two-sided intervals.',
        'files': {str(p): sha(p) for p in files},
    }
    write(PLAN, plan)
    return plan


def analyze(plan, rows):
    n = len(plan['instances'])
    def values(extract):
        return np.asarray([[extract(r['records'][cid]) for r in rows] for cid in IDS]).reshape(len(IDS), n, SEEDS)

    gaps = {cap: values(lambda r: r['gap'][cap]).mean(axis=2) for cap in plan['budgets']}
    windows = {name: values(lambda r: np.mean([r['targets'][level]['seconds'] for level in levels])).mean(axis=2)
               for name, levels in WINDOWS.items()}
    hits = {name: values(lambda r: sum(r['targets'][level]['hit'] for level in levels))
            for name, levels in WINDOWS.items()}
    rng = np.random.default_rng(1572611777)
    strata = {dist: [i for i, case in enumerate(plan['instances']) if case['dist'] == dist]
              for dist in search.old.roco.old.DISTS}
    assert all(len(rows) == REPEATS for rows in strata.values())
    draws = np.concatenate([rng.choice(rows, (20000, REPEATS)) for rows in strata.values()], axis=1)

    def interval(samples, tail=.025):
        return np.quantile(samples, [tail, 1 - tail]).tolist()

    def effects(data, simultaneous=False):
        original_old, original_new, adaptive_old, adaptive_new = data
        contrasts = {
            'adaptive_minus_original': ((adaptive_old - original_old) + (adaptive_new - original_new)) / 2,
            'new_minus_old': ((original_new - original_old) + (adaptive_new - adaptive_old)) / 2,
            'interaction': (adaptive_new - adaptive_old) - (original_new - original_old),
            'new_within_adaptive': adaptive_new - adaptive_old,
            'new_within_original': original_new - original_old,
        }
        result = {}
        for name, diff in contrasts.items():
            samples = diff[draws].mean(axis=1)
            row = {'difference': float(diff.mean()), 'ci95': interval(samples)}
            if simultaneous and name in list(contrasts)[:3]:
                row['simultaneous_ci95'] = interval(samples, .05 / 6)
            result[name] = row
        return result

    def target_result(data, attained):
        test, control = data[3], data[2]
        samples = test[draws].mean(axis=1) / control[draws].mean(axis=1)
        return {'ratio': float(test.mean() / control.mean()), 'ci95': interval(samples),
                'adjusted_upper': float(np.quantile(samples, 1 - .05 / 3)),
                'hit_delta_count': int(attained[3].sum() - attained[2].sum())}

    adjusted = {cap: float(np.quantile((gaps[cap][3] - gaps[cap][2])[draws].mean(axis=1), 1 - .05 / 3))
                for cap in ('2s', '5.09s')}
    targets = {name: target_result(data, hits[name]) for name, data in windows.items()}
    short_delta = float((gaps['2s'][3] - gaps['2s'][2]).mean())
    early = targets['early']
    overall = {
        cid: {'gap': {cap: float(data[i].mean()) for cap, data in gaps.items()},
              'targets': {name: {'seconds': float(data[i].mean()), 'hits': int(hits[name][i].sum()),
                                 'total': n * SEEDS * len(WINDOWS[name])} for name, data in windows.items()}}
        for i, cid in enumerate(IDS)
    }
    write(OUT / 'summary.json', {
        'instances': n, 'seeds_per_instance': SEEDS, 'configurations': len(IDS), 'api_calls': 0,
        'measurements': len(rows) * len(IDS), 'overall': overall,
        'gap_effects': {cap: effects(data, cap == '2s') for cap, data in gaps.items()},
        'early_time_effects': effects(windows['early']), 'adaptive_new_vs_old_target_time': targets,
        'adjusted_gap_upper': adjusted,
        'short_quality_confirmed': short_delta <= -.25 and adjusted['2s'] < 0,
        'speed_confirmed': early['ratio'] <= .90 and early['adjusted_upper'] < 1
        and adjusted['5.09s'] <= .25 and early['hit_delta_count'] >= 0,
    })
    write(OUT / 'state.json', {'status': 'completed', 'instances_done': n, 'blocks_done': len(rows)})
    print('Adaptive-distance factorial comparison complete', flush=True)


def run():
    plan = prepare()
    holdout.OUT = OUT
    engine.source = source
    if sys.argv[1:] == ['analyze']:
        rows = [read(OUT / 'raw' / f'{block["id"]}.json')
                for case in plan['instances'] for block in case['blocks']]
    else:
        solve, aco = search.old.roco.old.fd.fc.setup()
        models = {cid: engine.model(cid) for cid in [*plan['ids'], 'B0']}
        solve(np.random.default_rng(80).random((40, 2)), 80, models['B0'], aco, max_iterations=2)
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
