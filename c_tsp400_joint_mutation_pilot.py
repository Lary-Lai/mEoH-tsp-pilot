"""Replay two equal-slot EoH-style mutation policies on a measured TSP400 grid."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_fae_tsp400_local_neighborhood as local

prev, p = local.previous, local.p
OUT = local.OUT.with_name('20261213_TSP400_单改与联动生成等预算预试')
PLAN, DATA, STATE = (OUT/name for name in ('protocol.json', 'cases.npz', 'state.json'))
START = 'ants16_near40'
GRID = {f'ants{n}_near{w}': (i, j) for i, n in enumerate((14, 16, 18))
        for j, w in enumerate((36, 40, 44))}
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    prior = p.read(local.PLAN)
    p.base.timing.verify(prior)
    evidence = local.OUT/'summary.json'
    result = p.read(evidence)
    assert p.read(local.STATE)['status'] == 'completed'
    assert result['frozen']['protocol_sha256'] == p.sha(local.PLAN)
    assert result['holdout']['comparisons'][START]['promotion_supported']
    start = result['frozen']['configs'][START]
    configs = {**prior['configs'], **{cid: {**start, 'construction_ants': (14,16,18)[i], 'amount': (36,40,44)[j]}
                                    for cid, (i,j) in GRID.items()}}
    sizes = {**{f'screen{i}': 1 for i in range(1, 3)}, **{f'holdout{i}': 1 for i in range(1, 7)}}
    maps = p.base.timing.datasets(DATA, sizes, 13926121300)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key:p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 32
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
    rng = random.Random(2536121301)
    for index, group in enumerate(maps.values()):
        assert Counter(c['dist'] for c in group) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(group)
        for j, case in enumerate(group):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2536121500 + 100*index + 2*j + k for k in range(2)]
    files = [Path(__file__), DATA, local.PLAN, evidence, local.OUT/'frozen_finalists.json', Path(local.__file__)]
    plan = {**prior, 'files': {**prior['files'], **{str(f): p.sha(f) for f in files}},
            'maps': maps, 'configs': configs, 'grid': GRID, 'start': START,
            'search_seeds': [2536121701, 2536121702, 2536121703, 2536121704], 'slots_per_arm': 4,
            'rule': 'Replay on the measured grid. Each arm evaluates four distinct proposals beyond the shared start. '
                    'Both choose the best eligible visited parent with an unseen adjacent point. One arm allows '
                    'only axial and the other allows axial and diagonal moves. Reveal scores in visited order only.',
            'selection': 'Choose fastest visited candidate with fast guards and two-second point loss <= .10 pp, '
                         'including the start as a fallback. Freeze winners before the common independent maps.',
            'bootstrap_seed': 2536121302, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


def replay(screen, plan):
    limits = plan['pair_gates']
    eligible = {START} | {cid for cid, v in screen['comparisons'].items()
                          if v['fast_hit_loss_pp']['estimate'] <= limits['fast_hit_loss_pp']
                          and v['fast_quality_loss_pp']['estimate'] <= limits['fast_quality_loss_pp']
                          and v['two_second_quality_loss_pp']['estimate'] <= limits['two_second_loss_upper_pp']}
    times = screen['fast_diagnostics']
    repeats = {}
    for seed in plan['search_seeds']:
        arms = {}
        for arm in ('single', 'joint'):
            rng = random.Random(seed)
            seen, history = {START}, []
            for _ in range(plan['slots_per_arm']):
                parents = sorted(seen & eligible, key=lambda cid: (times[cid]['fast_seconds'], cid))
                # Ineligible candidates can extend reach if eligible parents exhaust their options.
                for parent in parents + sorted(seen-eligible):
                    u, v = GRID[parent]
                    choices = []
                    for cid in sorted(GRID.keys()-seen):
                        i, j = GRID[cid]
                        delta = abs(u-i), abs(v-j)
                        if max(delta) == 1 and (arm == 'joint' or sum(delta) == 1):
                            choices.append(cid)
                    if choices:
                        break
                assert choices
                cid = rng.choice(choices)
                seen.add(cid)
                history.append({'parent': parent, 'candidate': cid})
            winner = min(seen & eligible, key=lambda cid: (times[cid]['fast_seconds'], cid))
            arms[arm] = {'history': history, 'nominee': winner}
        repeats[str(seed)] = arms
    return repeats


def compare(rows, cases, frozen, holdout, plan):
    values = defaultdict(list)
    for row in rows:
        if row['mode'] == 'fast':
            values[row['candidate'], row['map']].append(row['return_seconds'])
    draws = p.base.bootstrap(cases, plan)
    limits = plan['pair_gates']
    outcomes = {}
    for seed, picks in frozen['repeats'].items():
        a, b = (picks[arm]['nominee'] for arm in ('joint', 'single'))
        x, y = (p.np.asarray([p.np.mean(values[cid, case['id']]) for case in cases]) for cid in (a, b))
        ratio = p.runner.stats(x, draws, y)
        probe = holdout['comparisons'].get(a, {})
        base = holdout['comparisons'].get(b)
        single_guard = b == START or (base['fast_hit_loss_pp']['estimate'] <= limits['fast_hit_loss_pp']
                                    and base['fast_quality_loss_pp']['estimate'] <= limits['fast_quality_loss_pp'])
        outcomes[seed] = {'joint': a, 'single': b,
                          'joint_saving_vs_single': 1-ratio['estimate'],
                          'ci95': [1-ratio['ci95'][1], 1-ratio['ci95'][0]],
                          'increment_confirmed': bool(probe.get('promotion_supported', False)
                                                      and single_guard and ratio['ci95'][1] < 1)}
    return outcomes


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    prev.fused.move_class = prev.fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    evaluate = p.bind(prev.evaluate, OUT=OUT, STATE=STATE)
    assess = p.bind(prev.summarize, START=START)
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        path = OUT/'screen'/'summary.json'
        if path.exists():
            screen = p.read(path)
        else:
            ids = [START, *(cid for cid in GRID if cid != START)]
            screen = assess(*evaluate('screen', meter, plan, ids), ids, plan, False)
            p.write(path, screen)
        repeats = replay(screen, plan)
        nominees = sorted({v['nominee'] for arms in repeats.values() for v in arms.values()}-{START})
        frozen = {'protocol_sha256': p.sha(PLAN), 'screen_sha256': p.sha(path),
                  'nominees': nominees, 'repeats': repeats}
        receipt = OUT/'frozen_finalists.json'
        if receipt.exists():
            assert p.read(receipt) == frozen
        else:
            p.write(receipt, frozen)
        holdout, outcomes = None, {}
        if nominees:
            print(f'Equal-slot replay complete: {len(nominees)} distinct nominees frozen.', flush=True)
            ids = [START, *nominees]
            rows, cases = evaluate('holdout', meter, plan, ids)
            holdout = assess(rows, cases, ids, plan, True)
            outcomes = compare(rows, cases, frozen, holdout, plan)
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'screen': screen, 'frozen': frozen,
                                 'holdout': holdout, 'paired_search_results': outcomes, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout' if nominees else 'screen', 'api_calls': 0})


class Measurements(prev.fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=prev.source.trajectory, stopped=stop)


if __name__ == '__main__':
    p.bind(prev.source.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
