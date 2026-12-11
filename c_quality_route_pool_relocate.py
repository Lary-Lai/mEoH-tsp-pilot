"""Factorial test of alternate TSP400 tours and single-city moves within two seconds."""
from collections import Counter
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_speed_seed_quality_search as prior

fused, p = prior.fused, prior.p
OUT = prior.OUT.with_name('20261210_多路线与单城移动_等时对照')
PLAN, DATA, STATE = (OUT / k for k in ('protocol.json', 'cases.npz', 'state.json'))
MODES = {'pool_2opt': (True, False), 'single_relocate': (False, True), 'pool_relocate': (True, True)}
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(prior.PLAN)
    p.base.timing.verify(source)
    summary = p.read(prior.OUT / 'summary.json')
    assert p.read(prior.STATE)['status'] == 'completed' and summary['holdout'] is None
    assert summary['protocol_sha256'] == p.sha(prior.PLAN)
    assert not (prior.OUT / 'holdout').exists()
    assert not p.read(prior.OUT / 'frozen_finalists.json')['nominated']
    speed = source['quality_controls'][0]
    parent = source['configs'][speed]
    assert parent['fused_near'] and parent['refine_at'] == 1.5
    configs = {**source['configs'], **{cid: {**parent, 'route_pool': pool, 'relocate': relocate}
                                    for cid, (pool, relocate) in MODES.items()}}
    pending = OUT / 'cases_build.npz'
    maps = p.base.timing.datasets(pending, {'smoke': 1, 'screen1': 1, 'screen2': 1, 'screen3': 1}, 11826121000)
    with p.np.load(pending, allow_pickle=False) as fresh:
        arrays = {key: fresh[key] for key in fresh.files}
    hashes = {key: p.base.fingerprint(value) for key, value in arrays.items()}
    new = set(hashes.values())
    held = {}
    with p.np.load(prior.DATA, allow_pickle=False) as reserve:
        for name, cases in source['maps'].items():
            if name.startswith('holdout'):
                maps[name] = cases
                for case in cases:
                    cid = case['id']
                    arrays[cid] = reserve[cid]
                    held[cid] = p.base.fingerprint(arrays[cid])
                    assert held[cid] == case['coordinate_sha256']
    assert len(new) == 16 and len(set(held.values())) == len(held) == 24 and len(arrays) == 40
    assert not new.intersection(held.values())
    reserved = set(held.values())
    history = {file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE / 'runs').rglob('*.npz'))
    for file in sorted(history - {pending.resolve(), DATA.resolve()}):
        forbidden = new if file == prior.DATA.resolve() else new | reserved
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in forbidden for row in points.reshape(-1, 400, 2)), file
    rng = random.Random(2336121001)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, 1)
        if not stage.startswith('holdout'):
            rng.shuffle(cases)
            for j, case in enumerate(cases):
                case['coordinate_seed'] = case.pop('seed') + 3000000000
                case['coordinate_sha256'] = hashes[case['id']]
                case['solver_seeds'] = [2336121200 + 100*i + 2*j + k for k in range(2)]
    p.np.savez_compressed(pending, **arrays)
    pending.replace(DATA)
    locked = [Path(__file__), DATA, prior.PLAN, prior.DATA, prior.OUT / 'summary.json',
              prior.OUT / 'frozen_finalists.json']
    plan = {**source, 'files': {**source['files'], **{str(f): p.sha(f) for f in locked}},
            'maps': maps, 'configs': configs, 'quality_controls': [speed], 'quality_variants': list(MODES),
            'route_pool_rules': {'buffer_size': 24, 'from_each_iteration': 3, 'max_alternatives': 2,
                                 'max_relative_length': 1.05, 'min_edge_difference': .15, 'turn_scans': 12},
            'refinement_rules': 'At 1.50 s, 2-opt to improvement exhaustion. Relocate arms try one-city moves '
                                'when 2-opt is exhausted and then return to 2-opt. Multiple routes rotate in turns.',
            'holdout_source': str(prior.DATA), 'bootstrap_seed': 2336121020}
    p.write(PLAN, plan)
    return plan


def tour_edges(route):
    before = p.np.roll(route, 1)
    return set(zip(p.np.minimum(before, route), p.np.maximum(before, route)))


def alternate_routes(incumbent, cost, buffer, rules):
    groups = [tour_edges(incumbent)]
    alternatives = []
    for value, route in buffer:
        if value > cost * rules['max_relative_length']:
            break
        edges = tour_edges(route)
        if all(len(edges - previous) >= len(route)*rules['min_edge_difference'] for previous in groups):
            groups.append(edges)
            alternatives.append((value, route))
            if len(alternatives) == rules['max_alternatives']:
                break
    return alternatives


def relocate_city(matrix, route, cost, epsilon):
    np, torch = p.np, p.torch
    n = len(route)
    u, w = np.roll(route, 1), np.roll(route, -1)
    removal = matrix[u, w] - matrix[u, route] - matrix[route, w]
    insert = matrix[route[None, :], route[:, None]] + matrix[route[:, None], w[None, :]]
    delta = insert - matrix[route, w][None, :] + removal[:, None]
    i = np.arange(n)
    delta[i, i] = delta[i, (i - 1) % n] = np.inf
    a, j = np.unravel_index(np.argmin(delta), delta.shape)
    if delta[a, j] >= -epsilon:
        return None
    new = np.insert(np.delete(route, a), j + int(j < a), route[a])
    length = p.previous.timing.prior.closed_length
    if length(matrix, route) - length(matrix, new) <= epsilon:
        return None
    nodes = torch.from_numpy(new)[None, :]
    value = float(torch.from_numpy(matrix)[nodes, torch.roll(nodes, 1, dims=1)].sum(dim=1)[0])
    return (value, new.tolist()) if value < cost else None


def polish(now, origin, matrix, nearest, routes, events, plan, buffer, relocate):
    started, deadline = now(), plan['deadlines']['2s']
    if started >= deadline:
        return None
    timing = p.previous.timing
    pairs = timing.diagnostic.legal_pairs(len(matrix))
    rules = plan['route_pool_rules']
    source = events[-1]
    incumbent = p.np.asarray(routes[source['route_key']])
    alternatives = alternate_routes(incumbent, source['objective'], buffer, rules)
    lanes = [(source['objective'], incumbent), *alternatives]
    for cost, tour in alternatives:
        p.base.audit_route(tour, cost, matrix)

    def best_pair(distances, route, _nearest, _count):
        delta = timing.prior.changes(distances, route, pairs)
        i = int(p.np.argmin(delta))
        return pairs, pairs[i], float(delta[i])

    attempt = p.bind(timing.attempt_repair, best_pair=best_pair)
    best_cost, best_route = source['objective'], source['route_key']
    scans, publications = [], 0
    ordinal = source['iteration']
    active = list(range(len(lanes)))
    while active and now() < deadline:
        following = []
        for index in active:
            cost, route = lanes[index]
            for _ in range(rules['turn_scans']):
                if now() >= deadline:
                    break
                _, improved = attempt(matrix, route, nearest, cost, plan)
                method = '2opt'
                if improved is None and relocate and now() < deadline:
                    improved = relocate_city(matrix, route, cost, plan['accept_epsilon'])
                    method = 'relocate'
                finished = now()
                scans.append({'route': index, 'method': method, 'accepted': improved is not None,
                              'finished': finished})
                if improved is None or finished >= deadline:
                    break
                cost, tour = improved
                route = p.np.asarray(tour)
                if cost < best_cost:
                    publications += 1
                    best_route, best_cost = f'{ordinal}:refine{publications}', cost
                    routes[best_route] = tour
                    events.append({'iteration': ordinal, 'route_key': best_route, 'objective': cost,
                                   'seconds': finished, 'source': 'refine', 'origin_index': index,
                                   'method': method})
            else:
                lanes[index] = (cost, route)
                following.append(index)
        active = following
    return {'requested_switch': origin, 'started': started, 'finished': now(),
            'before_route': source['route_key'], 'before_cost': source['objective'],
            'after_route': best_route, 'after_cost': best_cost, 'alternatives': len(alternatives),
            'buffer_selected_costs': [cost for cost, _ in alternatives], 'scans': scans}


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    pool, relocate = spec.get('route_pool', False), spec.get('relocate', False)
    if not (pool or relocate):
        return fused.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)
    buffer, collecting = [], pool
    rules = plan['route_pool_rules']
    fast_aco = fused.transfer.prior.fallback_solver(aco, spec['fallback_mode'])
    if pool:
        class CollectingACO(fast_aco):
            def gen_path_costs(self, paths):
                costs = super().gen_path_costs(paths)
                if collecting:
                    for index in p.np.argsort(costs.numpy(), kind='stable')[:rules['from_each_iteration']]:
                        buffer.append((float(costs[index]), paths[:, index].numpy().copy()))
                    buffer.sort(key=lambda item: item[0])
                    del buffer[rules['buffer_size']:]
                return costs
        fast_aco = CollectingACO

    def refine(now, origin, matrix, nearest, routes, events, plan):
        nonlocal collecting
        collecting = False
        return polish(now, origin, matrix, nearest, routes, events, plan, buffer, relocate)

    moves = fused.move_class
    near = p.bind(p.overhead.trajectory, FastNearMoves=moves)
    run = p.bind(p.previous.trajectory, refine=refine,
                 overhead=SimpleNamespace(FastNearMoves=moves, trajectory=near))
    return run(points, seed, spec, fast_aco, ref, plan, fixed=fixed)


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def acceptance(meter, plan):
    path = OUT / 'acceptance.json'
    if path.exists():
        assert p.read(path)['protocol_sha256'] == p.sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    points, seed = meter.archive[case['id']], case['solver_seeds'][0]
    ref, configs = {'baseline': 1., 'target': 0.}, plan['configs']
    original = trajectory(points, seed, configs[plan['quality_controls'][0]], meter.aco, ref, plan, fixed=8)
    visible = lambda result: [(x['objective'], x['route_key'], x['pheromone_sha256']) for x in result['trace']]
    assert not original['algorithm_error'] and len(original['trace']) == 8
    checks = {}
    for cid in MODES:
        stop()
        fixed = trajectory(points, seed, configs[cid], meter.aco, ref, plan, fixed=8)
        assert not fixed['algorithm_error'] and visible(original) == visible(fixed) and fixed['routes'] == original['routes']
        timed = trajectory(points, seed, configs[cid], meter.aco, ref, plan)
        ph = timed['refinement']
        assert not timed['algorithm_error'] and ph and ph['after_cost'] <= ph['before_cost']
        assert all(e['seconds'] < plan['deadlines']['2s'] for e in timed['events'] if e['source'] == 'refine')
        checks[cid] = {'alternatives': ph['alternatives'],
                       'alternate_route_scans': sum(x['route'] > 0 for x in ph['scans']),
                       'relocate_calls': sum(x['method'] == 'relocate' for x in ph['scans'])}
    assert all(checks[cid]['alternatives'] > 0 and checks[cid]['alternate_route_scans'] > 0
               for cid, (pool, _) in MODES.items() if pool)
    assert checks['single_relocate']['relocate_calls'] > 0
    p.write(path, {'protocol_sha256': p.sha(PLAN), 'fixed_iterations_identical': 8, 'timed_checks': checks})
    print('Acceptance passed: identical fixed construction, alternative routes and relocation exercised.', flush=True)


def run(plan):
    p.bind(prior.run, OUT=OUT, PLAN=PLAN, DATA=DATA, STATE=STATE,
           stop=stop, Measurements=Measurements, acceptance=acceptance)(plan)


if __name__ == '__main__':
    p.bind(prior.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
