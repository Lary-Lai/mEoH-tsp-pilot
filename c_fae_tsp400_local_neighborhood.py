"""Screen nearby ant-count and neighborhood-width pairs with frozen late refinement."""
from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_fae_tsp400_ablation as previous

p = previous.p
OUT = previous.OUT.with_name('20261213_TSP400_联合参数局部筛选')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
START = previous.START
PAIRS = {'ants16_near40': (16, 40), 'ants14_near40': (14, 40), 'ants18_near40': (18, 40),
         'ants16_near36': (16, 36), 'ants16_near44': (16, 44)}
IDS = (START, *PAIRS)
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    old = p.read(previous.PLAN)
    p.base.timing.verify(old)
    prior_summary = previous.OUT/'summary.json'
    summary = p.read(prior_summary)
    assert p.read(previous.STATE)['status'] == 'completed'
    assert summary['frozen']['protocol_sha256'] == p.sha(previous.PLAN)
    anchor, center = (old['configs'][cid] for cid in (START, 'ants16_near40'))
    assert anchor['k'] == 9 and center == {**anchor, 'construction_ants': 16, 'amount': 40}
    configs = {**old['configs'], **{cid: {**anchor, 'construction_ants': n, 'amount': width}
                                 for cid, (n, width) in PAIRS.items()}}
    sizes = {**{f'screen{i}': 1 for i in range(1, 4)}, **{f'holdout{i}': 1 for i in range(1, 7)}}
    maps = p.base.timing.datasets(DATA, sizes, 13726121300)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 36
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history - {DATA.resolve()}):
        with p.np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2516121301)
    for i, cases in enumerate(maps.values()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2516121500 + 100*i + 2*j + k for k in range(2)]
    locked = [Path(__file__), DATA, previous.PLAN, prior_summary, Path(previous.__file__)]
    plan = {**old, 'files': {**old['files'], **{str(path): p.sha(path) for path in locked}}, 'maps': maps,
            'configs': configs, 'ablation_ids': list(IDS), 'local_ant_width_pairs': PAIRS,
            'bootstrap_seed': 2516121302, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


class Measurements(previous.fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=previous.source.trajectory, stopped=stop)


if __name__ == '__main__':
    evaluate = p.bind(previous.evaluate, OUT=OUT, STATE=STATE)
    run = p.bind(previous.run, OUT=OUT, PLAN=PLAN, DATA=DATA, STATE=STATE, IDS=IDS,
                 stop=stop, Measurements=Measurements, evaluate=evaluate)
    p.bind(previous.source.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
