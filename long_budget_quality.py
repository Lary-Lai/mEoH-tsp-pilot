"""Test whether a frozen challenger improves on C3_MEOH_15 at a longer budget."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrated_search as search
import numpy as np

pilot, engine = search.pilot, search.engine
read, write, sha = search.read, search.write, search.sha
OUT = HERE / 'runs/long_budget_quality01'
PLAN = OUT / 'protocol.json'
DATA = OUT / 'datasets' / 'cases.npz'
LEADER = 'C3_MEOH_15'
IDS = [LEADER, 'C2_PARETO_01', 'C1_SO_15', *search.old.STRONG]
CAPS = {'2s': 2., '5.09s': pilot.CAPS['5.09s'], '8s': 8., '12s': 12.}
REPEATS = 4
SEEDS = 2
MARGIN_PP = .25


def prepare():
    for folder in (OUT / 'raw', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        protocol = read(PLAN)
        search.old.timing.verify(protocol)
        return protocol
    original_path = search.OUT / 'protocol.json'
    original = read(original_path)
    search.old.timing.verify(original)
    frozen = search.OUT / 'frozen_nominees.json'
    hashes = read(frozen)['candidate_sha256']
    for cid in IDS:
        assert sha(search.source(cid)) == hashes[cid], cid

    instances = search.old.timing.datasets(DATA, {'long': REPEATS}, 5626113000)['long']
    with np.load(DATA) as fresh:
        fingerprints = {x.tobytes() for x in fresh.values()}
        assert len(fingerprints) == 16
    for archive in HERE.glob('runs/*/datasets/*.npz'):
        if archive != DATA:
            with np.load(archive) as previous:
                assert not fingerprints & {x.tobytes() for x in previous.values()}, archive
    for i, case in enumerate(instances):
        case['blocks'] = [{'id': f'{case["id"]}_seed{j + 1}', 'dist': case['dist'],
                           'seed': 1582611000 + 23 * i + j} for j in range(SEEDS)]
    paths = [Path(__file__), original_path, frozen, DATA, *(Path(p) for p in original['files']),
             *(search.source(cid) for cid in IDS)]
    protocol = {
        'api_calls': 0, 'ids': IDS, 'leader': LEADER, 'instances': instances, 'seeds_per_instance': SEEDS,
        'budgets': CAPS, 'margin_pp': MARGIN_PP,
        'objective': 'Gap relative to same-instance and seed B0 at iteration 40. Record the last fully completed iteration at each time cap.',
        'quality_endpoint': 'At 12s, challenger mean gap at least 0.25 pp lower than leader and simultaneous one-sided upper bound <0.',
        'crossover': 'Also require challenger mean gap at least 0.25 pp higher than leader at 2s and simultaneous one-sided lower bound >0.',
        'intervals': 'Average the two solver seeds per instance. Paired bootstrap, 20000 draws stratified by distribution. Bonferroni across 5 long-budget and 5 short-budget directional comparisons. 5.09s and 8s are descriptive.',
        'timing': 'Serial single thread with shuffled order per matched block. Keep invalid attempts and rerun a whole block after high CPU load or DD2 interruption.',
        'files': {str(path): sha(path) for path in paths},
    }
    write(PLAN, protocol)
    return protocol


def analyze(protocol, rows):
    ids, instances, caps = protocol['ids'], protocol['instances'], protocol['budgets']
    total = len(instances)
    values = {cap: np.asarray([[row['records'][cid]['gap'][cap] for row in rows] for cid in ids])
              .reshape(len(ids), total, SEEDS).mean(axis=2) for cap in caps}
    rng = np.random.default_rng(1582611777)
    groups = {dist: [i for i, case in enumerate(instances) if case['dist'] == dist]
              for dist in search.old.roco.old.DISTS}
    assert all(len(group) == REPEATS for group in groups.values())
    draws = np.concatenate([rng.choice(group, (20000, REPEATS)) for group in groups.values()], axis=1)
    adjusted_tail = .05 / (2 * (len(ids) - 1))
    comparisons, quality_endpoints, crossovers = {}, [], []
    for i, cid in enumerate(ids[1:], 1):
        budgets = {}
        for cap, matrix in values.items():
            diffs = matrix[i] - matrix[0]
            bootstrap = diffs[draws].mean(axis=1)
            row = {'gap_difference_pp': float(diffs.mean()), 'ci95': np.quantile(bootstrap, [.025, .975]).tolist(),
                   'wins': int(np.sum(diffs < 0)),
                   'by_distribution': {dist: float(diffs[group].mean()) for dist, group in groups.items()}}
            if cap == '12s':
                row['adjusted_upper'] = float(np.quantile(bootstrap, 1 - adjusted_tail))
            if cap == '2s':
                row['adjusted_lower'] = float(np.quantile(bootstrap, adjusted_tail))
            budgets[cap] = row
        late, early = budgets['12s'], budgets['2s']
        if late['gap_difference_pp'] <= -MARGIN_PP and late['adjusted_upper'] < 0:
            quality_endpoints.append(cid)
            if early['gap_difference_pp'] >= MARGIN_PP and early['adjusted_lower'] > 0:
                crossovers.append(cid)
        comparisons[cid] = budgets
    overall = {cid: {cap: float(matrix[i].mean()) for cap, matrix in values.items()}
               for i, cid in enumerate(ids)}
    leader_by_budget = {cap: min(ids, key=lambda cid: (overall[cid][cap], cid)) for cap in caps}
    write(OUT / 'summary.json', {'api_calls': 0, 'instances': total, 'seeds_per_instance': SEEDS,
                                 'profiles': len(ids), 'measurements': len(rows) * len(ids),
                                 'overall_gap': overall, 'leader_by_budget': leader_by_budget,
                                 'vs_c3_meoh_15': comparisons, 'confirmed_quality_endpoints': quality_endpoints,
                                 'confirmed_crossovers': crossovers})
    write(OUT / 'state.json', {'status': 'completed', 'instances_done': total, 'blocks_done': len(rows)})
    print('Long-budget quality comparison complete', flush=True)


def run():
    protocol = prepare()
    blocks = [block for case in protocol['instances'] for block in case['blocks']]
    if sys.argv[1:] == ['analyze']:
        rows = [read(OUT / 'raw' / f'{block["id"]}.json') for block in blocks]
    else:
        pilot.OUT = OUT
        pilot.CAPS = protocol['budgets']
        engine.source = search.source
        solve, aco = search.old.roco.old.fd.fc.setup()
        solve(np.random.default_rng(81).random((40, 2)), 81, engine.model('B0'), aco, max_iterations=2)
        with np.load(DATA) as geometry:
            points = {block['id']: geometry[case['id']]
                      for case in protocol['instances'] for block in case['blocks']}
        rows = pilot.evaluate(blocks, protocol['ids'], points, solve, aco)
    assert all(row['valid'] for row in rows)
    analyze(protocol, rows)


if __name__ == '__main__':
    run()
