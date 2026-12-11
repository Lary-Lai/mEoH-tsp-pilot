"""Screen route refinement changes on a frozen accelerated speed reference."""
from collections import Counter, defaultdict
import msvcrt
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_accelerated_reference_panel as panel
import c_accelerated_four_arm_eoh as previous

fused, p = panel.fused, panel.p
OUT = panel.OUT.with_name('20261210_速度强起点_定向质量端筛选')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
REFINEMENTS = {
    'full_075': (0.75, 0),
    'full_125': (1.25, 0),
    'bridge_075': (0.75, 12),
    'bridge_125': (1.25, 12),
    'bridge_150': (1.50, 12),
}
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(panel.PLAN)
    p.base.timing.verify(source)
    freeze = panel.OUT / 'frozen_references.json'
    references = p.read(freeze)
    assert references['source_protocol_sha256'] == p.sha(panel.PLAN)
    assert references['source_summary_sha256'] == p.sha(panel.OUT / 'summary.json')
    speed, quality_control = references['speed'], 'quality_fused_near'
    assert speed == 'previous_speed_nominee_fused_near'
    assert all(references['configs'][cid] == source['configs'][cid] for cid in (speed, quality_control))
    parent = references['configs'][speed]
    configs = {**source['configs'], **{cid: {**parent, 'refine_at': at, 'refine_restarts': restarts}
                                       for cid, (at, restarts) in REFINEMENTS.items()}}
    sizes = {'smoke': 1, **{f'screen{i}': 1 for i in range(1, 4)},
             **{f'holdout{i}': 1 for i in range(1, 7)}}
    maps = p.base.timing.datasets(DATA, sizes, 11626121000)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 40
    history = {file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE / 'runs').rglob('*.npz'))
    for file in sorted(history - {DATA.resolve()}):
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    array = archive[key]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in array.reshape(-1, 400, 2)), file
    rng = random.Random(2316121001)
    for i, cases in enumerate(maps.values()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for pos, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2316121200 + 100*i + 2*pos + k for k in range(2)]
    locked = [Path(__file__), DATA, freeze, panel.PLAN, panel.OUT / 'summary.json',
              previous.ROOT / 'online' / 'summary.json', Path(p.previous.__file__),
              Path(p.previous.timing.__file__), Path(p.previous.timing.prior.__file__),
              Path(p.segmented.__file__), fused.DLL]
    plan = {**source, 'files': {**source['files'], **{str(file): p.sha(file) for file in locked}},
            'maps': maps, 'configs': configs, 'quality_controls': [speed, quality_control],
            'quality_variants': list(REFINEMENTS),
            'quality_gates': {'minimum_gain_pp': .25, 'maximum_hit_loss': .05, 'max_nominees': 2},
            'selection': 'Rank screen-qualified fresh variants by mean quality gain, then by time.',
            'confirmation': 'New 24 maps. Mean quality gain >= .25 pp and paired CI above zero, with hit guard.',
            'bootstrap_unit': 'pair solver seeds within each map, resample maps within each distribution',
            'bootstrap_draws': 20000, 'bootstrap_seed': 2316121020, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


def bridge_refine(now, origin, matrix, nearest, routes, events, plan, rng, restarts):
    deadline = plan['deadlines']['2s']
    started = now()
    if started >= deadline:
        return None
    timing = p.previous.timing
    pairs = timing.diagnostic.legal_pairs(len(matrix))

    def best_pair(distances, route, _nearest, _count):
        delta = timing.prior.changes(distances, route, pairs)
        i = int(p.np.argmin(delta))
        return pairs, pairs[i], float(delta[i])

    attempt = p.bind(timing.attempt_repair, best_pair=best_pair)
    source = events[-1]
    ordinal = source['iteration']
    best_key, best_cost = source['route_key'], source['objective']
    scans, bridges, publications = [], 0, 0
    edges = [len(matrix)*i//4 for i in range(5)]
    for restart in range(restarts + 1):
        if now() >= deadline:
            break
        route = p.np.asarray(routes[best_key])
        cost = best_cost
        if restart:
            a, b, c, d = [rng.randrange(lo+3, hi-3) for lo, hi in zip(edges, edges[1:])]
            route = p.np.concatenate((route[:a], route[c:d], route[b:c], route[a:b], route[d:]))
            nodes = p.torch.from_numpy(route)[None, :]
            cost = float(p.torch.from_numpy(matrix)[nodes, p.torch.roll(nodes, 1, dims=1)].sum(dim=1)[0])
            bridges += 1
        while now() < deadline:
            info, improved = attempt(matrix, route, nearest, cost, plan)
            finished = now()
            scans.append({'examined': info['evaluated'], 'accepted': improved is not None,
                          'finished': finished, 'restart': restart})
            if improved is None or finished >= deadline:
                break
            cost, path = improved
            route = p.np.asarray(path)
            if cost < best_cost:
                publications += 1
                best_key, best_cost = f'{ordinal}:refine{publications}', cost
                routes[best_key] = path
                events.append({'iteration': ordinal, 'route_key': best_key, 'objective': cost,
                               'seconds': now(), 'source': 'refine'})
    return {'requested_switch': origin, 'started': started, 'finished': now(),
            'before_route': source['route_key'], 'before_cost': source['objective'],
            'after_route': best_key, 'after_cost': best_cost, 'scans': scans, 'bridges': bridges}


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    restarts = spec.get('refine_restarts', 0)
    if not restarts or fixed is not None:
        return fused.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)
    assert spec['fused_near']
    rng = random.Random(seed ^ 0x7D051004)

    def refine(now, origin, matrix, nearest, routes, events, plan):
        return bridge_refine(now, origin, matrix, nearest, routes, events, plan, rng, restarts)

    fast_aco = fused.transfer.prior.fallback_solver(aco, spec['fallback_mode'])
    moves = fused.move_class
    near = p.bind(p.overhead.trajectory, FastNearMoves=moves)
    run = p.bind(p.previous.trajectory, refine=refine,
                 overhead=SimpleNamespace(FastNearMoves=moves, trajectory=near))
    return run(points, seed, spec, fast_aco, ref, plan)


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def acceptance(meter, plan):
    path = OUT / 'acceptance.json'
    if path.exists():
        assert p.read(path)['protocol_sha256'] == p.sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    points, seed = meter.archive[case['id']], case['solver_seeds'][0]
    configs = plan['configs']
    ref = {'baseline': 1., 'target': 0.}
    parent = configs[plan['quality_controls'][0]]
    fixed = trajectory(points, seed, parent, meter.aco, ref, plan, fixed=4)
    signature = lambda run: [(x['objective'], x['route_key'], x['pheromone_sha256']) for x in run['trace']]
    assert not fixed['algorithm_error'] and len(fixed['trace']) == 4
    for cid in REFINEMENTS:
        stop()
        fixed_variant = trajectory(points, seed, configs[cid], meter.aco, ref, plan, fixed=4)
        assert signature(fixed) == signature(fixed_variant) and fixed['routes'] == fixed_variant['routes']
    checked = trajectory(points, seed, configs['bridge_125'], meter.aco, ref, plan)
    phase = checked['refinement']
    assert not checked['algorithm_error'] and phase and phase['bridges'] > 0
    assert phase['after_cost'] <= phase['before_cost']
    assert all(a['objective'] > b['objective'] for a, b in zip(checked['events'], checked['events'][1:]))
    p.write(path, {'protocol_sha256': p.sha(PLAN), 'identical_fixed_construction': list(REFINEMENTS),
                   'fixed_iterations': 4, 'audited_bridge_restarts': phase['bridges']})
    print('Acceptance passed: common construction, route legality and refinement restart.', flush=True)


def assess(rows, cases, plan, ids, independent):
    scores = p.pilot.metrics(rows, ids)
    reference = plan['quality_controls'][0]
    assert all(p.pilot.valid(scores[cid]) for cid in plan['quality_controls'])
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['candidate'], row['map']].append(row)
    assert len(grouped) == len(ids)*len(cases) and all(len(v) == 2 for v in grouped.values())
    values = {cid: {key: p.np.asarray([p.np.mean([row[key] for row in grouped[cid, case['id']]])
                                      for case in cases]) for key in ('Q', 'T', 'H')}
              for cid in ids if p.pilot.valid(scores[cid])}
    draws = p.base.bootstrap(cases, plan)
    limits = plan['quality_gates']
    comparisons = {}
    for cid in ids:
        if cid == reference:
            continue
        if cid not in values:
            comparisons[cid] = {'eligible': False, 'passed': False}
            continue
        x, b = values[cid], values[reference]
        quality = p.runner.stats(b['Q'] - x['Q'], draws)
        ratio = p.runner.stats(x['T'], draws, b['T'])
        hit_loss = float((b['H'] - x['H']).mean())
        passed = (quality['estimate'] >= limits['minimum_gain_pp'] and hit_loss <= limits['maximum_hit_loss']
                  and (not independent or quality['ci95'][0] > 0))
        comparisons[cid] = {'eligible': True, 'quality_gain_pp': quality, 'time_ratio': ratio,
                            'hit_loss': hit_loss, 'passed': bool(passed),
                            'speed_quality_roles_distinct': bool(passed and independent and ratio['ci95'][0] > 1),
                            'quality_gain_by_distribution': {dist: float((b['Q'] - x['Q'])[
                                [case['dist'] == dist for case in cases]].mean()) for dist in p.base.DIST}}
    return {'measurements': len(rows), 'maps': len(cases), 'reference': reference,
            'scores': scores, 'comparisons': comparisons}


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    evaluate = p.bind(panel.prior.rescreen.evaluate, OUT=OUT, STATE=STATE)
    controls = plan['quality_controls']
    screen_ids = controls + plan['quality_variants']
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        acceptance(meter, plan)
        screen_path = OUT / 'screen_summary.json'
        if screen_path.exists():
            screen = p.read(screen_path)
        else:
            screen = assess(*evaluate('screen', meter, plan, screen_ids), plan, screen_ids, False)
            p.write(screen_path, screen)
        comparisons = screen['comparisons']
        qualified = [cid for cid in plan['quality_variants'] if comparisons[cid]['passed']]
        ranked = sorted(qualified, key=lambda cid: (-comparisons[cid]['quality_gain_pp']['estimate'],
                                                    comparisons[cid]['time_ratio']['estimate'], cid))
        ids = ranked[:plan['quality_gates']['max_nominees']]
        frozen = {'protocol_sha256': p.sha(PLAN), 'screen_sha256': p.sha(screen_path),
                  'nominated': ids, 'configs': {cid: plan['configs'][cid] for cid in ids}}
        path = OUT / 'frozen_finalists.json'
        if path.exists():
            assert p.read(path) == frozen
        else:
            p.write(path, frozen)
        holdout, confirmed = None, []
        print(f'Screen closed: {len(qualified)} qualified, {len(ids)} frozen.', flush=True)
        if ids:
            holdout_ids = controls + ids
            holdout = assess(*evaluate('holdout', meter, plan, holdout_ids), plan, holdout_ids, True)
            confirmed = [cid for cid in ids if holdout['comparisons'][cid]['passed']]
    p.write(OUT / 'summary.json', {'protocol_sha256': p.sha(PLAN), 'screen': screen, 'holdout': holdout,
                                   'confirmed_quality_candidates': confirmed, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout' if ids else 'screen',
                   'confirmed': confirmed, 'api_calls': 0})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            if STATE.exists() and p.read(STATE)['status'] == 'completed':
                return
            p.write(STATE, {'status': 'running', 'stage': 'preparation', 'api_calls': 0})
            run(prepare())
        except InterruptedError as exc:
            p.write(STATE, {**p.read(STATE), 'status': 'paused', 'reason': str(exc)})
            print(f'Paused: {exc}', flush=True)
        except Exception as exc:
            p.write(STATE, {**p.read(STATE), 'status': 'error', 'reason': repr(exc)})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
