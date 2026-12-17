"""Prospective paired comparison of the two pre-existing nomination rules."""
from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_tsp400_nomination_replay as replay

n, p, np = replay.study, replay.p, replay.np
OUT = n.OUT.with_name('20261214_TSP400_提名规则前瞻复验')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
PAIRS = ('pair1', 'pair2', 'pair3', 'pair4')
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    evidence = replay.OUT/'summary.json'
    historical_plan = replay.OUT/'protocol.json'
    result = p.read(evidence)
    assert result['protocol_sha256'] == p.sha(historical_plan)
    assert result['status'] == 'completed' and result['api_calls'] == result['solver_calls'] == 0
    assert all(result[design]['different_candidate_pairs'] > 0 for design in p.read(historical_plan)['designs'])
    source = p.read(n.PLAN)
    p.base.timing.verify(source)
    assert source['ids'] == p.read(historical_plan)['ids']
    sizes = {f'{pair}_{panel}{i}': 1 for pair in PAIRS for i in range(1, 4) for panel in n.PANELS}
    sizes.update({f'holdout{i}': 1 for i in range(1, 7)})
    maps = p.base.timing.datasets(DATA, sizes, 14726121400)
    with np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 120
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    checked = sorted(history - {DATA.resolve()})
    for path in checked:
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2616121401)
    for i, cases in enumerate(maps.values()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2616121500 + 100*i + 2*j + k for k in range(2)]
    inputs = (Path(__file__), DATA, n.PLAN, evidence, historical_plan)
    plan = {**source, 'maps': maps, 'paired_repetitions': list(PAIRS),
            'files': {**source['files'], **{str(path): p.sha(path) for path in inputs}},
            'bootstrap_seed': 2616121402, 'checked_historical_archives': len(checked),
            'primary': 'Count practical promotion passes per rule across all four paired repetitions. '
                       'Same nominee or same promotion outcome is a tie, including two failures. '
                       'Fallback to the reference is not a promotion. Report paired speed contrasts for '
                       'different choices. The shared 24-map holdout makes repeated nominees share evidence. '
                       'This small prospective comparison is descriptive at the nomination-rule level.',
            'api_calls': 0}
    p.write(PLAN, plan)
    return plan


class Measurements(n.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=n.prior.prior.trajectory, stopped=stop)


def freeze_pair(pair, meter, plan, evaluate, assess):
    ids = plan['ids']
    paths = {panel: OUT/f'{pair}_{panel}'/'per_seed.csv' for panel in n.PANELS}
    receipt = OUT/f'{pair}_frozen.json'
    if receipt.exists():
        frozen = p.read(receipt)
        assert frozen['protocol_sha256'] == p.sha(PLAN)
        assert frozen['panels_sha256'] == {panel: p.sha(path) for panel, path in paths.items()}
        return frozen
    panels, all_rows, all_cases = {}, [], []
    for panel in n.PANELS:
        rows, cases = evaluate(f'{pair}_{panel}', meter, plan, ids)
        assert len(cases) == 12 and len(rows) == 624
        panels[panel] = assess(rows, cases, ids, plan, False)
        all_rows.extend(rows)
        all_cases.extend(cases)
    pooled = assess(all_rows, all_cases, ids, plan, False)
    picks, scores = n.nominate(panels, pooled, plan)
    frozen = {'protocol_sha256': p.sha(PLAN), 'nominees': picks, 'eligible_scores': scores,
              'panels_sha256': {panel: p.sha(path) for panel, path in paths.items()}}
    p.write(receipt, frozen)
    print(f'{pair}: frozen {picks}', flush=True)
    return frozen


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    n.fused.move_class = n.fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    evaluate = p.bind(n.metrics.evaluate, OUT=OUT, STATE=STATE)
    assess = p.bind(n.metrics.summarize, START=n.START)
    with np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        frozen = {pair: freeze_pair(pair, meter, plan, evaluate, assess) for pair in PAIRS}
        finalists = [n.START, *sorted({cid for record in frozen.values() for cid in record['nominees'].values()} - {n.START})]
        rows, cases = evaluate('holdout', meter, plan, finalists)
        assert len(cases) == 24 and len(rows) == 96*len(finalists)
        holdout = assess(rows, cases, finalists, plan, True)
    comparisons = holdout['comparisons']
    outcomes = {}
    for pair, record in frozen.items():
        picks = record['nominees']
        passed = {rule: cid != n.START and comparisons[cid]['promotion_supported'] for rule, cid in picks.items()}
        tied = passed['pooled'] == passed['consistent']
        outcomes[pair] = {'nominees': picks, 'same_nominee': picks['pooled'] == picks['consistent'],
                          'promotion_supported': passed, 'winner': 'tie' if tied else next(k for k, v in passed.items() if v),
                          'consistent_vs_pooled_speed': n.contrast(rows, cases, picks, plan)}
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'pairs': outcomes,
                               'winner_counts': dict(Counter(row['winner'] for row in outcomes.values())),
                               'promotions': {rule: sum(row['promotion_supported'][rule] for row in outcomes.values())
                                              for rule in ('pooled', 'consistent')},
                               'holdout_hash': p.sha(OUT/'holdout'/'per_seed.csv'),
                               'holdout': holdout, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout', 'measurements': len(rows), 'api_calls': 0})


if __name__ == '__main__':
    p.bind(n.prior.prior.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
