"""Screen changes to TSP400 construction and repair before a zero-API search."""

from collections import defaultdict
import msvcrt
from pathlib import Path
import random
import sys
from types import FunctionType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.distributions import Categorical

import c_repair_directed_search_highqos as previous


search, segmented = previous.s, previous.segmented
pilot, base, runner = search.pilot, search.base, search.runner
read, write, sha = search.read, search.write, search.sha
OUT = previous.ROOT.parent / '20261204_近邻候选表与交叉换边_零API筛选'
PLAN = OUT / 'protocol.json'
DATA = OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_近邻候选表与交叉换边_20261204.txt')
MODES = {
    'near_list_12': ('near_list', 12),
    'near_list_24': ('near_list', 24),
    'crossing_32': ('crossing', 32),
    'crossing_96': ('crossing', 96),
}


def bind(function, **dependencies):
    """Reuse frozen functions with local dependencies, without replacing module globals."""
    return FunctionType(function.__code__, {**function.__globals__, **dependencies},
                        function.__name__, function.__defaults__, function.__closure__)


class NearListMoves:
    def pick_move(self, prev, mask, require_prob):
        near = self.move_neighbors[prev]
        unvisited = mask.gather(1, near)
        local = self.pheromone[prev[:, None], near] ** self.alpha
        local *= self.heuristic[prev[:, None], near] ** self.beta
        local *= unvisited
        fallback = torch.where(~unvisited.bool().any(dim=1))[0]
        local[fallback, 0] = 1
        dist = Categorical(local)
        picked = dist.sample()
        actions = near.gather(1, picked[:, None]).squeeze(1)
        log_probs = dist.log_prob(picked) if require_prob else None
        if fallback.numel():
            other_actions, other_probs = super().pick_move(prev[fallback], mask[fallback], require_prob)
            actions[fallback] = other_actions
            if require_prob:
                log_probs[fallback] = other_probs
        self.fallback_moves += fallback.numel()
        self.total_moves += len(prev)
        return actions, log_probs


def crossing_pairs(points, route, matrix, quota):
    vertices = points[route]
    ends = np.roll(vertices, -1, axis=0)
    vectors = ends - vertices
    anchors = np.argsort(-matrix[route, np.roll(route, -1)], kind='stable')[:32]
    starts, directions = vertices[anchors, None], vectors[anchors, None]

    def side(v, offset):
        return v[..., 0] * offset[..., 1] - v[..., 1] * offset[..., 0]

    a = side(directions, vertices[None, :] - starts)
    b = side(directions, ends[None, :] - starts)
    c = side(vectors[None, :], starts - vertices[None, :])
    d = side(vectors[None, :], ends[anchors, None] - vertices[None, :])
    rows, cols = np.nonzero((a * b < 0) & (c * d < 0))
    pairs = {}
    for row, col in zip(rows, cols):
        left, right = sorted((int(anchors[row]), int(col)))
        if 1 < right - left < len(route) - 1:
            pairs[left, right] = None
            if len(pairs) == quota:
                break
    return list(pairs)


def repair_with_crossings(points, quota):
    timing = pilot.frozen.frozen

    def repair(matrix, route, nearest, native_cost, plan):
        crossing_count = 0

        def best_pair(matrix, route, nearest, count):
            nonlocal crossing_count
            priority = crossing_pairs(points, route, matrix, quota)
            crossing_count = len(priority)
            original = timing.diagnostic.directed_pairs(matrix, route, nearest, count)
            pairs = list(dict.fromkeys([*priority, *original]))[:count]
            pairs.sort()
            deltas = timing.prior.changes(matrix, route, pairs)
            index = int(np.argmin(deltas))
            return pairs, pairs[index], float(deltas[index])

        core = bind(timing.attempt_repair, best_pair=best_pair)
        info, result = core(matrix, route, nearest, native_cost, plan)
        return {**info, 'prioritized_crossings': crossing_count}, result

    return repair


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    if 'mode' not in spec:
        return pilot.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)

    mode, amount = spec['mode'], spec['amount']
    if mode == 'crossing':
        original = pilot.frozen.trajectory
        repair = repair_with_crossings(points, amount)
        timing = SimpleNamespace(neighbor_table=pilot.frozen.frozen.neighbor_table,
                                 CAP=pilot.frozen.frozen.CAP, attempt_repair=repair)
        modified = bind(original, frozen=timing)
        run = bind(pilot.trajectory, frozen=SimpleNamespace(trajectory=modified))
        return run(points, seed, spec, aco, ref, plan, fixed=fixed)

    class NearListACO(NearListMoves, aco):
        def __init__(self, distances, heuristic, n_ants):
            super().__init__(distances, heuristic, n_ants=n_ants)
            nearest = pilot.frozen.frozen.neighbor_table(distances, amount)
            self.move_neighbors = torch.from_numpy(nearest)
            self.fallback_moves = self.total_moves = 0

    solver = None

    def construct(*args, **kwargs):
        nonlocal solver
        solver = NearListACO(*args, **kwargs)
        return solver

    result = pilot.trajectory(points, seed, spec, construct, ref, plan, fixed=fixed)
    return {**result, 'fallback_moves': solver.fallback_moves, 'total_moves': solver.total_moves}


def stop():
    search.stop()
    if segmented.power_status()['ac_line'] != 1:
        raise InterruptedError('AC power unavailable')


class Measurements(segmented.Measures):
    measure_block = bind(pilot.Measurements.block, trajectory=trajectory, stopped=stop)

    def block(self, folder, case, seed, order, configs):
        stop()
        frozen_order = case['order'][case['solver_seeds'].index(seed)]
        assert set(order) == set(frozen_order)
        return self.measure_block(folder, case, seed, frozen_order, configs)

    def check(self, folder, label, archive):
        stop()
        return super().check(folder, label, archive)


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(previous.ROOT / 'protocol.json')
    base.timing.verify(old)
    assert read(previous.ROOT / 'state.json')['status'] == 'completed'
    nominees = read(previous.ROOT / 'frozen_nominees.json')['nominees']
    shared = nominees['pair2']['SO']
    assert shared == nominees['pair2']['PARETO'] and shared['id'].startswith('fe3ae3632a')
    assert pilot.identifier(shared['spec']) == shared['id']
    screen_controls = {**old['controls'], 'shared': shared['id']}
    start = old['configs'][old['controls'][search.REF]]
    configs = {**old['configs'], shared['id']: shared['spec'],
               **{cid: {**start, 'mode': mode, 'amount': amount}
                  for cid, (mode, amount) in MODES.items()}}
    ids = [*screen_controls.values(), *MODES]

    batches = ['batch1', 'batch2', 'batch3', 'batch4']
    maps = base.timing.datasets(DATA, dict.fromkeys(['smoke', *batches], 1), 8526125500)
    with np.load(DATA, allow_pickle=False) as archive:
        identity = {name: base.fingerprint(archive[name]) for name in archive.files}
    fresh = set(identity.values())
    assert len(fresh) == len(identity) == 20
    history = {Path(p).resolve() for p in old['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                try:
                    points = archive[name]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in points.reshape(-1, 400, 2)), path

    rng = random.Random(1966120401)
    ordering = ids.copy()
    rng.shuffle(ordering)
    for i, batch in enumerate([*batches, 'smoke']):
        assert sorted(c['dist'] for c in maps[batch]) == sorted(base.DIST)
        rng.shuffle(maps[batch])
        for j, case in enumerate(maps[batch]):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = identity[case['id']]
            case['solver_seeds'] = [1966120600 + 8*i + 2*j + k for k in range(2)]
            offsets = [(8*i + 2*j + k) % len(ids) for k in range(2)]
            case['order'] = [ordering[k:] + ordering[:k] for k in offsets]

    locked = [Path(__file__), DESIGN, DATA, previous.ROOT / 'protocol.json',
              previous.ROOT / 'frozen_nominees.json', previous.ROOT / 'summary.json',
              Path(previous.__file__), Path(segmented.__file__)]
    plan = {**old, 'files': {**old['files'], **{str(p): sha(p) for p in locked}},
            'maps': maps, 'screen_controls': screen_controls, 'configs': configs,
            'batches': batches, 'modes': list(MODES), 'order_seed': 1966120401,
            'bootstrap_seed': 1966120412, 'deduplicated_against': list(map(str, sorted(history))),
            'execution_affinity': {'windows_logical_processor': previous.CORE, 'qos': 'HighQoS'},
            'api_calls': 0}
    write(PLAN, plan)
    return plan


def smoke(archive, aco, plan):
    path = OUT / 'smoke.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    stop()
    test = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    matrix = runner.distances(test)
    assert crossing_pairs(test, np.arange(4), matrix, 1) == [(0, 2)]

    rows = {}
    for case in plan['maps']['smoke']:
        points = archive[case['id']]
        seed = case['solver_seeds'][0]
        ref = {'baseline': 1., 'target': 0.}
        start = plan['screen_controls'][search.REF]
        common = pilot.trajectory(points, seed, plan['configs'][start], aco, ref, plan, fixed=12)
        for cid in [*plan['screen_controls'].values(), *plan['modes']]:
            spec = plan['configs'][cid]
            actual = trajectory(points, seed, spec, aco, ref, plan, fixed=12)
            assert len(actual['trace']) == 12 and not actual['algorithm_error']
            assert actual['events'] and all(r['evaluated'] == 256 for r in actual['repairs'])
            if spec.get('mode') == 'near_list':
                assert 0 < actual['fallback_moves'] < actual['total_moves']
                assert actual['total_moves'] == 12 * plan['ants'] * 399
            if spec.get('mode') == 'crossing':
                stable = lambda track: [(r['objective'], r['pheromone_sha256']) for r in track]
                assert stable(actual['trace']) == stable(common['trace'])
                assert all(0 <= r['prioritized_crossings'] <= spec['amount'] for r in actual['repairs'])
            rows.setdefault(cid, []).append({
                'map': case['id'], 'final_route': actual['events'][-1]['objective'],
                'fallback_moves': actual.get('fallback_moves'),
                'prioritized_crossings': sum(r.get('prioritized_crossings', 0) for r in actual['repairs']),
            })
    assert all(sum(r['prioritized_crossings'] for r in rows[cid]) > 0
               for cid in plan['modes'] if plan['configs'][cid]['mode'] == 'crossing')
    write(path, {'protocol_sha256': sha(PLAN), 'fixed_iterations': 12, 'rows': rows})
    print('Smoke passed on four independent maps.', flush=True)


def summarize(records, cases, plan):
    ids = [*plan['screen_controls'].values(), *plan['modes']]
    metrics = pilot.metric_rows(records, {c['id']: c for c in cases})
    assert len(metrics) == 32 * len(ids)
    controls = list(plan['screen_controls'].values())
    scores = pilot.metrics(metrics, ids)
    assert all(pilot.valid(scores[cid]) for cid in controls)
    qref = min(controls, key=lambda cid: (scores[cid]['Q'], cid))
    tref = min(controls, key=lambda cid: (scores[cid]['T'], cid))
    pairs = defaultdict(list)
    for row in metrics:
        pairs[row['candidate'], row['map']].append(row)
    draws = base.bootstrap(cases, plan)

    def values(cid, key):
        return np.array([np.mean([r[key] for r in pairs[cid, c['id']]]) for c in cases])

    comparisons = {}
    for cid in plan['modes']:
        point = pilot.improvement(cid, scores, {**plan, 'controls': plan['screen_controls']}, 'confirm')
        if point is None:
            comparisons[cid] = {'passed': False, 'point': None}
            continue
        q, t = values(cid, 'Q'), values(cid, 'T')
        against = {control: {
            'quality_gain_pp': runner.stats(values(control, 'Q') - q, draws),
            'time_ratio': runner.stats(t, draws, values(control, 'T')),
            'final_gap_loss_pp': runner.stats(values(cid, 'F') - values(control, 'F'), draws),
            'hit_delta_pp': runner.stats(100 * (values(cid, 'H') - values(control, 'H')), draws),
        } for control in controls}
        halves = [slice(0, 8), slice(8, 16)]
        q_gain = [float((values(qref, 'Q') - q)[ix].mean()) for ix in halves]
        t_gain = [float(1 - t[ix].mean() / values(tref, 'T')[ix].mean()) for ix in halves]
        directions = []
        if point['q_pass'] and min(q_gain) > 0:
            directions.append('quality')
        if point['s_pass'] and min(t_gain) > 0:
            directions.append('speed')
        comparisons[cid] = {'passed': bool(directions), 'directions': directions, 'point': point,
                            'halves': {'quality_gain_pp': q_gain, 'speed_saving': t_gain}, 'against': against}

    mechanisms = {}
    for cid, rows in records.items():
        trials = [r['result'] for r in rows]
        attempts = [step for r in trials for step in r['repairs']]
        counts = [r['hit_event']['iteration'] for r in trials if r['hit_event'] is not None]
        moves = sum(r.get('total_moves', 0) for r in trials)
        mechanisms[cid] = {
            'fallback_fraction': sum(r.get('fallback_moves', 0) for r in trials) / moves if moves else None,
            'first_hit_iteration_when_hit': float(np.mean(counts)) if counts else None,
            'repair_seconds_per_trial': sum(r['duration'] for r in attempts) / len(trials),
            'prioritized_crossings_per_repair': (
                sum(r.get('prioritized_crossings', 0) for r in attempts) / len(attempts) if attempts else None),
            'iterations_by_2s': float(np.mean([r['iterations_at']['2s'] for r in trials])),
        }
    runner.csv_atomic(OUT / 'per_seed.csv', metrics)
    return {'measurements': len(metrics), 'scores': scores, 'comparisons': comparisons,
            'quality_ref': qref, 'speed_ref': tref, 'mechanisms': mechanisms, 'api_calls': 0,
            'qualified': [cid for cid in plan['modes'] if comparisons[cid]['passed']],
            'protocol_sha256': sha(PLAN)}


def run(plan):
    if (OUT / 'state.json').exists() and read(OUT / 'state.json')['status'] == 'completed':
        print('Structure screen already completed.', flush=True)
        return
    progress = {'status': 'running', 'stage': 'smoke', 'api_calls': 0}
    write(OUT / 'state.json', progress)
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    models = {cid: engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            smoke(archive, aco, plan)
            meter = Measurements(archive, plan, solve, aco, models)
            ids = [*plan['screen_controls'].values(), *plan['modes']]
            result = {cid: [] for cid in ids}
            cases = []
            folder = OUT / 'screen'
            with np.load(search.calibration.previous.DATA, allow_pickle=False) as timing_archive:
                for i, batch in enumerate(plan['batches']):
                    group = plan['maps'][batch]
                    progress = {'status': 'running', 'stage': 'screen', 'completed_batches': i, 'api_calls': 0}
                    write(OUT / 'state.json', progress)
                    print(f'{batch}: timing four maps in paired blocks', flush=True)
                    accepted = meter.segment(folder, group, ids, plan['configs'], i, timing_archive)
                    for cid, rows in accepted.items():
                        result[cid].extend(rows)
                    cases.extend(group)
                    print(f'{batch}: accepted {sum(map(len, accepted.values()))} runs', flush=True)
            report = summarize(result, cases, plan)
        write(OUT / 'summary.json', report)
        write(OUT / 'state.json', {'status': 'completed', 'stage': 'screen', 'completed_batches': 4,
                                   'qualified': report['qualified'], 'api_calls': 0})
        print('Qualified modes:', report['qualified'], flush=True)
    except InterruptedError as exc:
        write(OUT / 'state.json', {**progress, 'status': 'paused', 'reason': str(exc)})
        print('Paused:', exc, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            segmented.pinned.set_process_core(previous.CORE)
            previous.set_highqos()
            print(f'Frozen protocol. Power: {segmented.power_status()}.', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
