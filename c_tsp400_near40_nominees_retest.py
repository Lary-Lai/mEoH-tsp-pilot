"""Independently revalidate four frozen TSP400 speed signals without API calls."""
from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_tsp400_near40_four_arm_eoh as prior
import c_fae_tsp400_ablation as metrics

p, fused = prior.p, prior.prior.fused
OUT = prior.ROOT.with_name('20261214_TSP400_四个速度候选冻结复验')
PLAN, DATA, STATE = (OUT / key for key in ('protocol.json', 'cases.npz', 'state.json'))
START = prior.START
PREFIXES = ('98805b3967', '905306a673', '2f992d1d99', '5a644b2b72')
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    old = prior.ROOT/'online'
    protocol, freeze, report = (old / f for f in ('protocol.json', 'frozen_finalists.json', 'summary.json'))
    source, fixed, result = (p.read(f) for f in (protocol, freeze, report))
    assert p.read(old/'state.json')['status'] == 'completed'
    assert result['frozen_sha256'] == p.sha(freeze)
    assert result['protocol_sha256'] == fixed['protocol_sha256'] == p.sha(protocol)
    p.base.timing.verify(source)
    nominees = []
    for prefix in PREFIXES:
        matched = [cid for cid in fixed['configs'] if cid.startswith(prefix)]
        assert len(matched) == 1 and p.pilot.identifier(fixed['configs'][matched[0]]) == matched[0]
        nominees.append(matched[0])
    assert nominees[:3] == [fixed['groups']['pair2'][arm]['speed'] for arm in ('GEN', 'SPEED', 'PARETO')]
    assert nominees[3] == fixed['groups']['pair1']['PARETO']['quality']
    maps = p.base.timing.datasets(DATA, {f'holdout{i}': 1 for i in range(1, 7)}, 14326121400)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 24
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
    rng = random.Random(2576121401)
    for i, cases in enumerate(maps.values()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2576121500 + 100*i + 2*j + k for k in range(2)]
    files = [Path(__file__), DATA, protocol, freeze, report, Path(metrics.__file__)]
    plan = {**source, 'files': {**source['files'], **{str(f): p.sha(f) for f in files}},
            'maps': maps, 'configs': {**source['configs'], **{cid: fixed['configs'][cid] for cid in nominees}},
            'ids': [START, *nominees], 'bootstrap_seed': 2576121402, 'api_calls': 0,
            'purpose': 'Confirm each fixed speed signal against the common reference. Three were speed nominees; '
                       'the fourth was selected post hoc by speed from frozen quality nominees.'}
    p.write(PLAN, plan)
    return plan


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=prior.prior.trajectory, stopped=stop)


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    evaluate = p.bind(metrics.evaluate, OUT=OUT, STATE=STATE)
    assess = p.bind(metrics.summarize, START=START)
    ids = plan['ids']
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        rows, cases = evaluate('holdout', meter, plan, ids)
        result = assess(rows, cases, ids, plan, True)
    assert result['measurements'] == 480 and result['maps'] == 24
    p.write(OUT/'summary.json', {**result, 'protocol_sha256': p.sha(PLAN), 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout', 'measurements': len(rows), 'api_calls': 0})


if __name__ == '__main__':
    p.bind(prior.prior.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
