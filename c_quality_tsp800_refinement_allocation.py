"""Test a reserved relocation opportunity within the fixed TSP800 quality budget."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_quality_return_cross_scale as cross

base, p, fused = cross.previous, cross.p, cross.fused
blocks = base.prior
relocate_city = blocks.prior.relocate_city
OUT = cross.OUT.with_name('20261210_TSP800_两秒精修时间分配')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
SCREEN = ('original_quality', 'block2_quality', 'reserved_quality')
DIAGNOSTIC = ('original_3s', 'block2_3s')
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(cross.PLAN)
    p.base.timing.verify(source)
    summary = p.read(cross.OUT/'summary.json')
    assert p.read(cross.STATE)['status'] == 'completed'
    assert summary['protocol_sha256'] == p.sha(cross.PLAN)
    assert not summary['scales']['800']['quality_confirmed']
    configs = {**source['configs'], 'reserved_quality': {**source['configs']['block2_quality'], 'reserve_at': 1.8},
               'original_3s': {**source['configs']['original_quality'], 'quality_cap': 3.},
               'block2_3s': {**source['configs']['block2_quality'], 'quality_cap': 3.}}
    assert all(configs[cid]['refine_at'] == 1.5 for cid in (*SCREEN, *DIAGNOSTIC))
    maps, arrays, excluded = {}, {}, []
    rng = random.Random(2436121001)
    labels = ['smoke', *(f'screen{i}' for i in range(1, 4)), *(f'holdout{i}' for i in range(1, 7))]
    for part, label in enumerate(labels):
        group = []
        for j, dist in enumerate(p.base.DIST):
            name = f'{label}_{dist}'
            seed = 12826121000 + 1000*part + 100*j
            for _ in range(128):
                points = cross.coords(800, dist, seed)
                if p.np.isfinite(points).all() and len(p.np.unique(points, axis=0)) == 800:
                    break
                excluded.append({'map': name, 'coordinate_seed': seed})
                seed += 1000000
            else:
                raise ValueError(f'Unable to generate distinct finite city positions for {name}')
            arrays[name] = points
            group.append({'id': name, 'scale': 800, 'dist': dist, 'coordinate_seed': seed,
                          'coordinate_sha256': p.base.fingerprint(points),
                          'solver_seeds': [2436121200 + 100*part + 2*j + k for k in range(2)]})
        rng.shuffle(group)
        maps[label] = group
    fresh = {case['coordinate_sha256'] for group in maps.values() for case in group}
    assert len(fresh) == len(arrays) == 40
    pending = OUT/'cases_build.npz'
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history - {pending.resolve(), DATA.resolve()}):
        with p.np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (800, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 800, 2)), path
    p.np.savez_compressed(pending, **arrays)
    pending.replace(DATA)
    locked = [Path(__file__), DATA, cross.PLAN, cross.OUT/'summary.json', Path(base.__file__)]
    plan = {**source, 'files': {**source['files'], **{str(path): p.sha(path) for path in locked}},
            'maps': maps, 'scales': [800], 'configs': configs, 'screen_ids': list(SCREEN),
            'rejected_coordinate_seeds': excluded,
            'allocation_rule': 'After 1.8 s, give one relocation turn to the incumbent before the next 2-opt scan. '
                               'Try a single-city move, then a two-city move if the first move supplies no gain. '
                               'Resume the ordinary refinement loop with available time.',
            'gates': {'quality_gain_pp': .25, 'max_hit_loss': .05},
            'diagnostic_rule': 'If the two-second screen fails, compare the two unchanged solvers with a '
                               'three-second quality cap on the same development maps.',
            'bootstrap_seed': 2436121020, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


def reserved_polish(now, origin, matrix, nearest, routes, events, plan, buffer, relocate, reserve_at, move_city):
    started, deadline = now(), plan['deadlines']['2s']
    if started >= deadline:
        return None
    assert not buffer and relocate
    timing = p.previous.timing
    pairs = timing.diagnostic.legal_pairs(len(matrix))

    def best_pair(distances, tour, _nearest, _count):
        delta = timing.prior.changes(distances, tour, pairs)
        i = int(p.np.argmin(delta))
        return pairs, pairs[i], float(delta[i])

    attempt = p.bind(timing.attempt_repair, best_pair=best_pair)
    source = events[-1]
    key, cost = source['route_key'], source['objective']
    route = p.np.asarray(routes[key])
    scans, forced, publications = [], False, 0
    while now() < deadline:
        method = '2opt'
        reserved_turn = not forced and now() >= reserve_at
        if reserved_turn:
            forced, method = True, 'relocate'
            move = move_city(matrix, route, cost, plan['accept_epsilon'])
        else:
            _, move = attempt(matrix, route, nearest, cost, plan)
            if move is None and now() < deadline:
                method = 'relocate'
                move = move_city(matrix, route, cost, plan['accept_epsilon'])
        finished = now()
        timely = move is not None and finished < deadline
        scans.append({'method': method, 'reserved': reserved_turn, 'accepted': timely, 'finished': finished})
        if finished >= deadline:
            break
        if not timely:
            if reserved_turn:
                continue
            break
        cost, tour = move
        route = p.np.asarray(tour)
        publications += 1
        key = f'{source["iteration"]}:refine{publications}'
        routes[key] = tour
        events.append({'iteration': source['iteration'], 'route_key': key, 'objective': cost,
                       'seconds': finished, 'source': 'refine', 'method': method, 'reserved': reserved_turn})
    return {'requested_switch': origin, 'started': started, 'finished': now(),
            'before_route': source['route_key'], 'before_cost': source['objective'],
            'after_route': key, 'after_cost': cost, 'scans': scans, 'reserved_turn_attempted': forced}


def trajectory(points, seed, spec, aco, reference, plan, fixed=None):
    cap = spec.get('quality_cap')
    if cap is not None:
        plan = {**plan, 'return_caps': {**plan['return_caps'], 'quality': cap},
                'deadlines': {**plan['deadlines'], '2s': cap}}
    if 'reserve_at' not in spec or fixed is not None:
        return base.trajectory(points, seed, spec, aco, reference, plan, fixed=fixed)

    def polish(now, origin, matrix, nearest, routes, events, plan, buffer, relocate):
        return reserved_polish(now, origin, matrix, nearest, routes, events, plan, buffer, relocate,
                               reserve_at=spec['reserve_at'], move_city=relocate_city)

    # Bind the strategy used by the frozen solve loop; its own relocate callback
    # will still try the existing single-city and two-city moves.
    profile = SimpleNamespace(prior=SimpleNamespace(polish=polish, relocate_city=relocate_city),
                              relocate_block=blocks.relocate_block)
    return p.bind(base.trajectory, prior=profile)(points, seed, spec, aco, reference, plan)


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def acceptance(meter, plan):
    path = OUT/'acceptance.json'
    if path.exists():
        assert p.read(path)['protocol_sha256'] == p.sha(PLAN)
        return
    cases = plan['maps']['smoke']
    case = cases[0]
    points, seed = meter.archive[case['id']], case['solver_seeds'][0]
    ref, configs = {'baseline': 1., 'target': 0.}, plan['configs']
    original = trajectory(points, seed, configs['original_quality'], meter.aco, ref, plan, fixed=8)
    signature = lambda run: [(x['objective'], x['route_key'], x['pheromone_sha256']) for x in run['trace']]
    assert len(original['trace']) == 8 and not original['algorithm_error']
    for cid in SCREEN[1:]:
        stop()
        fixed = trajectory(points, seed, configs[cid], meter.aco, ref, plan, fixed=8)
        assert not fixed['algorithm_error'] and signature(fixed) == signature(original)
        assert fixed['routes'] == original['routes']
    checks = {}
    for cid in ('reserved_quality', *DIAGNOSTIC):
        stop()
        measured = trajectory(points, seed, configs[cid], meter.aco, ref, plan)
        cap = configs[cid].get('quality_cap', 2.)
        assert measured['stop_reason'] == 'deadline' and measured['refinement'] and not measured['algorithm_error']
        assert measured['returned']['seconds'] <= cap <= measured['seconds']
        phase = measured['refinement']
        checks[cid] = {'cap': cap, 'returned_seconds': measured['seconds'],
                       'forced': phase.get('reserved_turn_attempted', False)}
    assert checks['reserved_quality']['forced']
    p.write(path, {'protocol_sha256': p.sha(PLAN), 'fixed_iterations_identical': 8, 'timed_checks': checks})
    print('Acceptance passed: common construction, reserved turn and valid 2 s and 3 s returns.', flush=True)


def evaluate(stage, partition, meter, plan, ids):
    rows, cases = [], []
    for i, (key, batch) in enumerate((k, v) for k, v in plan['maps'].items() if k.startswith(partition)):
        p.write(STATE, {'status': 'running', 'stage': stage, 'completed_batches': i, 'api_calls': 0})
        # The three-second check reuses reference routes on the same maps.
        records = meter.evaluate(OUT/partition, batch, list(ids), plan['configs'], i*3)
        base_rows = p.pilot.metric_rows(records, {c['id']: c for c in batch})
        for row, raw in zip(base_rows, (item for cid in records for item in records[cid])):
            result, ref = raw['result'], raw['reference']
            cid = row['candidate']
            assert cid == raw['identity']['candidate']
            cap = plan['configs'][cid].get('quality_cap', 2.)
            assert not row['failure'] and result['returned']['seconds'] <= cap
            phase = result['refinement']
            scans = phase['scans'] if phase else []
            movements = [x for x in scans if x.get('method') == 'relocate' and x['finished'] < cap]
            gain = sum((previous['objective'] - event['objective'])*100/ref['baseline']
                       for previous, event in zip(result['events'], result['events'][1:])
                       if event.get('method') == 'relocate')
            row.update(Q=p.runner.gap(result['returned']['objective'], ref['baseline']),
                       H=int(result['returned']['objective'] <= ref['target']),
                       return_seconds=result['seconds'], cap=cap, relocation_scans=len(movements),
                       relocation_moves=sum(x['accepted'] for x in movements), relocation_gain_pp=gain,
                       forced=int(bool(phase and phase.get('reserved_turn_attempted'))))
        rows.extend(base_rows)
        cases.extend(batch)
        print(f'{stage} {key}: {len(base_rows)} accepted returns.', flush=True)
    folder = OUT/stage
    folder.mkdir(exist_ok=True)
    p.runner.csv_atomic(folder/'per_seed.csv', rows)
    return rows, cases


def assess(rows, cases, ids, plan, independent=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row['candidate'], row['map']].append(row)
    assert len(groups) == len(ids)*len(cases) and all(len(group) == 2 for group in groups.values())
    values = {cid: {key: p.np.asarray([p.np.mean([row[key] for row in groups[cid, c['id']]]) for c in cases])
                    for key in ('Q', 'H', 'return_seconds')} for cid in ids}
    draws = p.base.bootstrap(cases, plan)
    base_q, base_h = values[ids[0]]['Q'], values[ids[0]]['H']
    comparisons = {}
    for cid in ids[1:]:
        gain = p.runner.stats(base_q-values[cid]['Q'], draws)
        hits = p.runner.stats(base_h-values[cid]['H'], draws)
        comparisons[cid] = {'quality_gain_pp': gain, 'hit_loss': hits,
                            'passed': bool(gain['estimate'] >= plan['gates']['quality_gain_pp']
                                           and hits['estimate'] <= plan['gates']['max_hit_loss']
                                           and (not independent or gain['ci95'][0] > 0))}
    if 'reserved_quality' in ids:
        comparisons['reserved_quality']['gain_vs_block2_pp'] = p.runner.stats(
            values['block2_quality']['Q']-values['reserved_quality']['Q'], draws)
    diagnostics = {}
    for cid in ids:
        own = [row for row in rows if row['candidate'] == cid]
        diagnostics[cid] = {'relocation_attempted_in': sum(row['relocation_scans'] > 0 for row in own),
                            'relocation_accepted_in': sum(row['relocation_moves'] > 0 for row in own),
                            'forced_in': sum(row['forced'] for row in own),
                            'relocation_moves': sum(row['relocation_moves'] for row in own),
                            'mean_relocation_gain_pp': float(p.np.mean([row['relocation_gain_pp'] for row in own])),
                            'target_hits': sum(row['H'] for row in own)}
    return {'maps': len(cases), 'measurements': len(rows), 'comparisons': comparisons, 'diagnostics': diagnostics}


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
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        acceptance(meter, plan)
        screen_path = OUT/'screen'/'summary.json'
        if screen_path.exists():
            screen = p.read(screen_path)
        else:
            screen = assess(*evaluate('screen', 'screen', meter, plan, SCREEN), SCREEN, plan)
            p.write(screen_path, screen)
        qualified = screen['comparisons']['reserved_quality']['passed']
        freeze = {'protocol_sha256': p.sha(PLAN), 'screen_sha256': p.sha(screen_path),
                  'qualified': qualified,
                  'config': plan['configs']['reserved_quality'] if qualified else None}
        frozen = OUT/'frozen_decision.json'
        if frozen.exists():
            assert p.read(frozen) == freeze
        else:
            p.write(frozen, freeze)
        holdout, diagnostic = None, None
        if qualified:
            print('Reserved policy qualified; opening independent maps.', flush=True)
            holdout = assess(*evaluate('holdout', 'holdout', meter, plan, SCREEN), SCREEN, plan, independent=True)
        else:
            print('Two-second screen closed below the gate; opening the three-second development diagnostic.', flush=True)
            diagnostic = assess(*evaluate('diagnostic_3s', 'screen', meter, plan, DIAGNOSTIC), DIAGNOSTIC, plan)
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'screen': screen, 'frozen': freeze,
                                   'holdout': holdout, 'diagnostic_3s': diagnostic, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout' if qualified else 'diagnostic_3s',
                   'qualified': qualified, 'api_calls': 0})


if __name__ == '__main__':
    p.bind(blocks.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
