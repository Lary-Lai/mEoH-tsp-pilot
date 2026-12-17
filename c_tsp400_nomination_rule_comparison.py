"""Compare pooled-mean and two-panel-consistency nomination on common timed results."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_tsp400_near40_nominees_retest as previous

prior, metrics, p, fused = previous.prior, previous.metrics, previous.p, previous.fused
OUT = prior.ROOT.with_name('20261214_TSP400_双开发面板提名规则对照')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
START = previous.START
PANELS = ('panel_a', 'panel_b')
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    origin = prior.ROOT/'online'
    protocol, freeze, result_path = (origin / name for name in ('protocol.json', 'frozen_finalists.json', 'summary.json'))
    source, frozen, result = (p.read(path) for path in (protocol, freeze, result_path))
    p.base.timing.verify(source)
    assert p.read(origin/'state.json')['status'] == 'completed'
    assert p.sha(protocol) == frozen['protocol_sha256'] == result['protocol_sha256']
    assert p.sha(freeze) == result['frozen_sha256']
    assert len(frozen['configs']) == 12
    assert all(p.pilot.identifier(config) == cid for cid, config in frozen['configs'].items())
    assert source['return_caps'] == {'fast': 1.25, 'quality': 2.}
    sizes = {**{f'{panel}{i}': 1 for panel in PANELS for i in range(1, 4)},
             **{f'holdout{i}': 1 for i in range(1, 7)}}
    maps = p.base.timing.datasets(DATA, sizes, 14526121400)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 48
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history-{DATA.resolve()}):
        with p.np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2596121401)
    for i, cases in enumerate(maps.values()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2596121500 + 100*i + 2*j + k for k in range(2)]
    files = [Path(__file__), DATA, protocol, freeze, result_path, Path(previous.__file__), Path(metrics.__file__)]
    plan = {**source, 'files': {**source['files'], **{str(f): p.sha(f) for f in files}},
            'maps': maps, 'ids': [START, *sorted(frozen['configs'])],
            'configs': {**source['configs'], **frozen['configs']},
            'nomination': {'shared_eligibility': 'On pooled development data, fast hit loss <= 5 pp, fast route '
                                                 'gap loss <= .25 pp, two-second gap loss point estimate <= .10 pp.',
                           'pooled': 'Rank eligible candidates by pooled speed saving.',
                           'consistent': 'Require positive saving on both panels, rank by the weaker panel.',
                           'tie_break': 'Identifier. No eligible nominee falls back to the common reference.'},
            'bootstrap_seed': 2596121402, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


def nominate(panels, pooled, plan):
    gates = plan['pair_gates']
    eligible = [cid for cid, row in pooled['comparisons'].items()
                if row['fast_hit_loss_pp']['estimate'] <= gates['fast_hit_loss_pp']
                and row['fast_quality_loss_pp']['estimate'] <= gates['fast_quality_loss_pp']
                and row['two_second_quality_loss_pp']['estimate'] <= gates['two_second_loss_upper_pp']]
    scores = {cid: {**{panel: panels[panel]['comparisons'][cid]['speed_saving']['estimate'] for panel in PANELS},
                    'pooled': pooled['comparisons'][cid]['speed_saving']['estimate']}
              for cid in eligible}
    best_pooled = min(eligible, key=lambda cid: (-scores[cid]['pooled'], cid), default=START)
    stable = {cid: min(scores[cid][panel] for panel in PANELS) for cid in eligible}
    best_stable = min((cid for cid in stable if stable[cid] > 0),
                      key=lambda cid: (-stable[cid], cid), default=START)
    return {'pooled': best_pooled, 'consistent': best_stable}, scores


def contrast(rows, cases, picks, plan):
    groups = defaultdict(list)
    for row in rows:
        if row['mode'] == 'fast':
            groups[row['candidate'], row['map']].append(row['return_seconds'])
    a, b = (p.np.asarray([p.np.mean(groups[picks[rule], case['id']]) for case in cases])
            for rule in ('consistent', 'pooled'))
    stats = p.runner.stats(a, p.base.bootstrap(cases, plan), b)
    return {'saving': 1-stats['estimate'], 'ci95': [1-stats['ci95'][1], 1-stats['ci95'][0]]}


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=prior.prior.trajectory, stopped=stop)


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    while p.segmented.power_status()['ac_line'] != 1:
        p.search.stop()
        p.write(STATE, {'status': 'waiting_for_ac', 'stage': 'power', 'api_calls': 0})
        time.sleep(15)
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
        panels, pooled_rows, pooled_cases = {}, [], []
        for panel in PANELS:
            rows, cases = evaluate(panel, meter, plan, ids)
            assert len(cases) == 12 and len(rows) == 624
            panels[panel] = assess(rows, cases, ids, plan, False)
            pooled_rows.extend(rows)
            pooled_cases.extend(cases)
        pooled = assess(pooled_rows, pooled_cases, ids, plan, False)
        picks, scores = nominate(panels, pooled, plan)
        frozen = {'protocol_sha256': p.sha(PLAN), 'nominees': picks, 'eligible_scores': scores,
                  'panels_sha256': {panel: p.sha(OUT/panel/'per_seed.csv') for panel in PANELS}}
        receipt = OUT/'frozen_nominees.json'
        if receipt.exists():
            assert p.read(receipt) == frozen
        else:
            p.write(receipt, frozen)
        print(f'Both nominations frozen: {picks}.', flush=True)
        finalists = list(dict.fromkeys([START, *picks.values()]))
        rows, cases = evaluate('holdout', meter, plan, finalists)
        assert len(cases) == 24 and len(rows) == 96*len(finalists)
        holdout = assess(rows, cases, finalists, plan, True)
        direct = contrast(rows, cases, picks, plan)
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'panels': panels, 'pooled': pooled,
                               'frozen': frozen, 'holdout': holdout, 'consistent_vs_pooled': direct, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout', 'measurements': len(rows), 'api_calls': 0})


if __name__ == '__main__':
    p.bind(prior.prior.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
