"""Test moving short blocks after ordinary single-route refinement stalls."""
from collections import defaultdict
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_quality_route_pool_relocate as prior

p, fused = prior.p, prior.fused
quality = prior.prior
OUT = prior.OUT.with_name('20261210_单路线多城移动_质量端筛选')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
SINGLE = 'single_relocate'
MODES = {'single_block2': (2,), 'single_block23': (2, 3)}
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(prior.PLAN)
    p.base.timing.verify(source)
    for predecessor in (prior, quality):
        assert p.read(predecessor.STATE)['status'] == 'completed'
        assert p.read(predecessor.OUT/'summary.json')['holdout'] is None
        assert not (predecessor.OUT/'holdout').exists()
    assert source['configs'][SINGLE]['refine_at'] == 1.5
    assert source['configs'][SINGLE]['relocate'] and not source['configs'][SINGLE]['route_pool']
    configs = {**source['configs'], **{name: {**source['configs'][SINGLE], 'block_sizes': list(sizes)}
                                     for name, sizes in MODES.items()}}
    scratch = OUT/'cases_build.npz'
    maps = p.base.timing.datasets(scratch, {'smoke': 1, 'screen1': 1, 'screen2': 1, 'screen3': 1}, 12026121000)
    with p.np.load(scratch, allow_pickle=False) as archive:
        arrays = {cid: archive[cid] for cid in archive.files}
    new = {p.base.fingerprint(points) for points in arrays.values()}
    rng = random.Random(2356121001)
    for i, cases in enumerate(maps.values()):
        assert sorted(case['dist'] for case in cases) == sorted(p.base.DIST)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = p.base.fingerprint(arrays[case['id']])
            case['solver_seeds'] = [2356121200 + 100*i + 2*j + k for k in range(2)]
    reserve = {}
    with p.np.load(prior.DATA, allow_pickle=False) as archive:
        for stage, cases in source['maps'].items():
            if stage.startswith('holdout'):
                maps[stage] = cases
                for case in cases:
                    cid = case['id']
                    reserve[cid] = archive[cid]
                    assert p.base.fingerprint(reserve[cid]) == case['coordinate_sha256']
    held = {p.base.fingerprint(points) for points in reserve.values()}
    assert len(new) == 16 and len(held) == len(reserve) == 24 and not new.intersection(held)
    copies = {prior.DATA.resolve(), quality.DATA.resolve()}
    history = {file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(history - {scratch.resolve(), DATA.resolve()}):
        forbidden = new if file in copies else new | held
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in forbidden for row in points.reshape(-1, 400, 2)), file
    p.np.savez_compressed(scratch, **arrays, **reserve)
    scratch.replace(DATA)
    locked = [Path(__file__), DATA, prior.DATA, prior.PLAN, prior.OUT/'summary.json',
              prior.OUT/'frozen_finalists.json', Path(prior.__file__)]
    plan = {**source, 'files': {**source['files'], **{str(f): p.sha(f) for f in locked}},
            'maps': maps, 'configs': configs, 'quality_variants': [SINGLE, *MODES],
            'selection': 'Select up to two qualified configurations, with single-city fallback allowed.',
            'refinement_rules': 'After 2-opt stalls, try single-city relocation, then listed block sizes in '
                                'ascending order. Resume 2-opt after any accepted move.',
            'holdout_source': str(prior.DATA), 'bootstrap_seed': 2356121020}
    p.write(PLAN, plan)
    return plan


def relocate_block(matrix, route, cost, epsilon, size):
    np, torch = p.np, p.torch
    n = len(route)
    before = np.roll(route, 1)
    last, after = np.roll(route, 1-size), np.roll(route, -size)
    nxt = np.roll(route, -1)
    removal = matrix[before, after] - matrix[before, route] - matrix[last, after]
    delta = matrix[route[None, :], route[:, None]] + matrix[last[:, None], nxt[None, :]]
    delta -= matrix[route, nxt][None, :]
    delta += removal[:, None]
    starts = np.arange(n)[:, None]
    forbidden = (starts + np.arange(-1, size)[None, :]) % n
    delta[starts, forbidden] = np.inf
    i, j = np.unravel_index(np.argmin(delta), delta.shape)
    if delta[i, j] >= -epsilon:
        return None
    shifted = np.roll(route, -i)
    offset = (j - i) % n + 1
    changed = np.concatenate((shifted[size:offset], shifted[:size], shifted[offset:]))
    length = p.previous.timing.prior.closed_length
    if length(matrix, route) - length(matrix, changed) <= epsilon:
        return None
    path = torch.from_numpy(changed)[None, :]
    value = float(torch.from_numpy(matrix)[path, torch.roll(path, 1, dims=1)].sum(dim=1)[0])
    return (value, changed.tolist()) if value < cost else None


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    sizes = spec.get('block_sizes', [])
    if not sizes or fixed is not None:
        return prior.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)
    diagnostics = {str(size): {'examined': 0, 'accepted': 0} for size in sizes}

    def polish(now, origin, matrix, nearest, routes, events, rules, buffer, relocate):
        deadline = rules['deadlines']['2s']

        def move(matrix, route, cost, epsilon):
            outcome = prior.relocate_city(matrix, route, cost, epsilon)
            if outcome is not None:
                return outcome
            for size in sizes:
                if now() >= deadline:
                    break
                counts = diagnostics[str(size)]
                counts['examined'] += 1
                outcome = relocate_block(matrix, route, cost, epsilon, size)
                if outcome is not None and now() < deadline:
                    counts['accepted'] += 1
                    return outcome
            return None

        run = p.bind(prior.polish, relocate_city=move)
        return run(now, origin, matrix, nearest, routes, events, rules, buffer, relocate)

    solve = p.bind(prior.trajectory, polish=polish)
    result = solve(points, seed, spec, aco, ref, plan)
    result['block_moves'] = diagnostics
    return result


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def acceptance(meter, plan):
    path = OUT/'acceptance.json'
    if path.exists():
        assert p.read(path)['protocol_sha256'] == p.sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    points, seed = meter.archive[case['id']], case['solver_seeds'][0]
    ref, configs = {'baseline': 1., 'target': 0.}, plan['configs']
    baseline = trajectory(points, seed, configs[SINGLE], meter.aco, ref, plan, fixed=8)
    signature = lambda result: [(r['objective'], r['route_key'], r['pheromone_sha256']) for r in result['trace']]
    assert not baseline['algorithm_error'] and len(baseline['trace']) == 8
    checks = {}
    for cid, sizes in MODES.items():
        stop()
        fixed = trajectory(points, seed, configs[cid], meter.aco, ref, plan, fixed=8)
        assert not fixed['algorithm_error'] and signature(fixed) == signature(baseline)
        assert fixed['routes'] == baseline['routes']
        timed = trajectory(points, seed, configs[cid], meter.aco, ref, plan)
        phase = timed['refinement']
        assert not timed['algorithm_error'] and phase and phase['after_cost'] <= phase['before_cost']
        assert all(event['seconds'] < 2 for event in timed['events'] if event['source'] == 'refine')
        checks[cid] = timed['block_moves']
        assert checks[cid][str(sizes[0])]['examined'] > 0
    p.write(path, {'protocol_sha256': p.sha(PLAN), 'fixed_iterations_identical': 8, 'block_moves': checks})
    print('Acceptance passed: common fixed construction and legal timed block refinements.', flush=True)


def assess(rows, cases, plan, ids, independent):
    result = quality.assess(rows, cases, plan, ids, independent)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['candidate'], row['map']].append(row['Q'])
    if p.pilot.valid(result['scores'][SINGLE]):
        draws = p.base.bootstrap(cases, plan)
        single = p.np.asarray([p.np.mean(grouped[SINGLE, case['id']]) for case in cases])
        for cid in ids:
            if cid in MODES and p.pilot.valid(result['scores'][cid]):
                candidate = p.np.asarray([p.np.mean(grouped[cid, case['id']]) for case in cases])
                result['comparisons'][cid]['increment_vs_single_pp'] = p.runner.stats(single-candidate, draws)
    return result


def run(plan):
    reused_evaluate = p.bind(quality.panel.prior.rescreen.evaluate, OUT=OUT, STATE=STATE)

    def evaluate(stage, meter, plan, ids):
        # Keep the single-city comparator on the holdout even if only a block variant is nominated.
        return reused_evaluate(stage, meter, plan, list(dict.fromkeys([*ids, SINGLE])))

    def assess_with_single(rows, cases, plan, ids, independent):
        return assess(rows, cases, plan, list(dict.fromkeys([*ids, SINGLE])), independent)

    evaluation = SimpleNamespace(prior=SimpleNamespace(rescreen=SimpleNamespace(evaluate=evaluate)))
    p.bind(quality.run, OUT=OUT, PLAN=PLAN, DATA=DATA, STATE=STATE, stop=stop,
           Measurements=Measurements, acceptance=acceptance, assess=assess_with_single,
           panel=evaluation)(plan)


if __name__ == '__main__':
    p.bind(quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
