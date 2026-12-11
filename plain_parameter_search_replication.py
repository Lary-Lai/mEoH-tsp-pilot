"""Three fresh, zero-API replications of the ordinary parameter search."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain_parameter_search as base
import numpy as np

OUT = HERE / 'runs/plain_parameter_search02_retry'
DATA = OUT / 'datasets/cases.npz'
PLAN = OUT / 'protocol.json'
SEARCH_SEEDS = [1592612021, 1592612022, 1592612023]
ORIGINAL_OUT = HERE / 'runs/plain_parameter_search01'
ORIGINAL_PLAN = ORIGINAL_OUT / 'protocol.json'


def source(cid):
    if cid.startswith('TUNE_'):
        return OUT / 'candidates' / f'{cid}.json'
    return base.search.source(cid)


def prepare():
    for folder in (OUT / 'raw', OUT / 'candidates', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        protocol = base.read(PLAN)
        base.search.old.timing.verify(protocol)
        return protocol

    earlier = base.read(ORIGINAL_PLAN)
    base.search.old.timing.verify(earlier)
    assert base.read(ORIGINAL_OUT / 'state.json')['status'] == 'completed'
    old, champion = base.read(base.search.source(base.CONTROL)), base.read(base.search.source(base.CHAMPION))
    prior = set()
    for path in HERE.glob('runs/plain_parameter_search*/candidates/TUNE_*.json'):
        prior.add(tuple(sorted(base.read(path).items())))
    groups, configurations = {}, []
    for i, seed in enumerate(SEARCH_SEEDS, 4):
        ids = []
        for j, params in enumerate(base.sample(seed, old), 1):
            key = tuple(sorted(params.items()))
            assert params not in (old, champion) and key not in prior and params not in configurations
            configurations.append(params)
            cid = f'TUNE_{i}_{j:02d}'
            ids.append(cid)
            base.write(source(cid), params)
        groups[f'run{i}'] = {'seed': seed, 'ids': ids}

    cases = base.search.old.timing.datasets(DATA, {'dev': 1, 'test': base.HOLDOUT_PER_DIST}, 5826113000)
    with np.load(DATA) as fresh:
        fingerprints = {x.tobytes() for x in fresh.values()}
        assert len(fingerprints) == 20
    for prior_data in HERE.glob('runs/*/datasets/*.npz'):
        if prior_data != DATA:
            with np.load(prior_data) as archive:
                assert not fingerprints & {x.tobytes() for x in archive.values()}, prior_data
    for i, instance in enumerate(cases['test']):
        instance['blocks'] = [{'id': f'{instance["id"]}_seed{j + 1}', 'dist': instance['dist'],
                               'seed': 1592621000 + 29 * i + j} for j in range(base.HOLDOUT_SOLVER_SEEDS)]
    paths = [Path(__file__), ORIGINAL_PLAN, DATA, *(Path(p) for p in earlier['files']),
             *(source(cid) for group in groups.values() for cid in group['ids'])]
    protocol = {
        'api_calls': 0, 'search_groups': groups, 'cases': cases, 'budgets': earlier['budgets'],
        'quality_targets': earlier['quality_targets'], 'search_bounds': base.BOUNDS,
        'common_start': base.CONTROL, 'external_reference': base.CHAMPION,
        'search': 'Three new independent Latin-hypercube draws of 12 configurations in the pre-registered 4D range. Configurations are deduplicated against every ordinary-search run.',
        'nomination': earlier['nomination'], 'match': earlier['match'], 'statistics': earlier['statistics'],
        'files': {str(path): base.sha(path) for path in paths},
    }
    base.write(PLAN, protocol)
    return protocol


def run():
    # Reuse the frozen search procedure unchanged after replacing only its run-specific constants.
    base.OUT, base.DATA, base.PLAN, base.SEARCH_SEEDS = OUT, DATA, PLAN, SEARCH_SEEDS
    base.source, base.prepare = source, prepare
    base.run()


if __name__ == '__main__':
    run()
