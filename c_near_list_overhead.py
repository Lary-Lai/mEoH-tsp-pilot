"""Compare a low-overhead implementation of the frozen 24-neighbor rule."""

from collections import defaultdict
import msvcrt
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.distributions import Categorical

import c_repair_structure_screen as previous


search, segmented, pilot, base = previous.search, previous.segmented, previous.pilot, previous.base
read, write, sha = previous.read, previous.write, previous.sha
OLD, FAST = 'near_list_24', 'near_list_24_fast'
OUT = previous.OUT.parent / '20261204_24近邻选点开销_零API对照'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_24近邻选点开销对照_20261204.txt')


class FastNearMoves:
    def cache_near(self, distances, amount):
        assert self.alpha == self.beta == 1
        nearest = pilot.frozen.frozen.neighbor_table(distances, amount)
        self.move_neighbors = torch.from_numpy(nearest)
        self.edge_indices = self.move_neighbors + torch.arange(self.problem_size)[:, None] * self.problem_size
        self.local_heuristic = self.heuristic.gather(1, self.move_neighbors)
        self.fallback_moves = self.total_moves = 0

    def pick_move(self, prev, mask, require_prob):
        near = self.move_neighbors.index_select(0, prev)
        valid = mask.gather(1, near)
        weights = self.pheromone.flatten()[self.edge_indices.index_select(0, prev)]
        weights *= self.local_heuristic.index_select(0, prev)
        weights *= valid
        no_near = valid.amax(dim=1) == 0
        weights[:, 0].masked_fill_(no_near, 1)

        if require_prob:
            distribution = Categorical(weights)
            selection = distribution.sample()
            log_probs = distribution.log_prob(selection)
        else:
            probabilities = weights / weights.sum(-1, keepdim=True)
            selection = torch.multinomial(probabilities, 1, replacement=True).squeeze(1)
            log_probs = None

        actions = near.gather(1, selection[:, None]).squeeze(1)
        fallback = torch.where(no_near)[0]
        if fallback.numel():
            other, other_probs = super().pick_move(prev[fallback], mask[fallback], require_prob)
            actions[fallback] = other
            if require_prob:
                log_probs[fallback] = other_probs
        self.fallback_moves += fallback.numel()
        self.total_moves += len(prev)
        return actions, log_probs


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    if spec.get('implementation') != 'cached_near':
        return previous.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)

    class CachedACO(FastNearMoves, aco):
        def __init__(self, distances, heuristic, n_ants):
            super().__init__(distances, heuristic, n_ants=n_ants)
            self.cache_near(distances, spec['amount'])

    solver = None

    def construct(*args, **kwargs):
        nonlocal solver
        solver = CachedACO(*args, **kwargs)
        return solver

    result = pilot.trajectory(points, seed, spec, construct, ref, plan, fixed=fixed)
    return {**result, 'fallback_moves': solver.fallback_moves, 'total_moves': solver.total_moves}


class Measurements(previous.Measurements):
    measure_block = previous.bind(pilot.Measurements.block, trajectory=trajectory, stopped=previous.stop)


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    prior = read(previous.PLAN)
    base.timing.verify(prior)
    assert read(previous.OUT / 'state.json')['status'] == 'completed'
    original = prior['configs'][OLD]
    assert (original['mode'], original['amount']) == ('near_list', 24)
    configs = {cid: prior['configs'][cid] for cid in [*prior['screen_controls'].values(), OLD]}
    configs[FAST] = {**original, 'implementation': 'cached_near'}
    ids = [*prior['screen_controls'].values(), OLD, FAST]

    groups = [*prior['batches'], 'smoke']
    maps = base.timing.datasets(DATA, dict.fromkeys(groups, 1), 8626127000)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprint = {k: base.fingerprint(archive[k]) for k in archive.files}
    fresh = set(fingerprint.values())
    assert len(fresh) == len(fingerprint) == 20
    history = {Path(p).resolve() for p in prior['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (previous.runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    array = archive[key]
                except ValueError:
                    continue
                if array.shape[-2:] == (400, 2) and array.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in array.reshape(-1, 400, 2)), path

    rng = random.Random(1976120401)
    rng.shuffle(ids)
    for i, group in enumerate(groups):
        batch = maps[group]
        assert sorted(c['dist'] for c in batch) == sorted(base.DIST)
        rng.shuffle(batch)
        for j, case in enumerate(batch):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprint[case['id']]
            case['solver_seeds'] = [1976120600 + 8*i + 2*j + k for k in range(2)]
            offsets = [(8*i + 2*j + k) % len(ids) for k in range(2)]
            case['order'] = [ids[offset:] + ids[:offset] for offset in offsets]

    locked = [Path(__file__), Path(previous.__file__), DESIGN, DATA, previous.PLAN,
              previous.OUT / 'summary.json']
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}},
            'maps': maps, 'configs': configs, 'modes': [OLD, FAST], 'order_seed': 1976120401,
            'bootstrap_seed': 1976120412, 'deduplicated_against': list(map(str, sorted(history))),
            'fixed_iterations': 24, 'api_calls': 0}
    write(PLAN, plan)
    return plan


def without_times(rows):
    timing = {'seconds', 'duration', 'selection_seconds', 'swap_seconds'}
    return [{k: v for k, v in row.items() if k not in timing} for row in rows]


def smoke(archive, aco, plan):
    path = OUT / 'smoke.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    rows = []
    for case in plan['maps']['smoke']:
        points = archive[case['id']]
        assert base.fingerprint(points) == case['coordinate_sha256']
        for i, seed in enumerate(case['solver_seeds']):
            previous.stop()
            order = (OLD, FAST) if i == 0 else (FAST, OLD)
            fixed = plan['fixed_iterations']
            ref = {'baseline': 1., 'target': 0.}
            pair = {cid: trajectory(points, seed, plan['configs'][cid], aco, ref, plan, fixed=fixed)
                    for cid in order}
            ordinary, optimized = pair[OLD], pair[FAST]
            assert len(ordinary['trace']) == len(optimized['trace']) == fixed
            assert not ordinary['algorithm_error'] and not optimized['algorithm_error']
            for key in ('trace', 'events', 'repairs'):
                assert without_times(ordinary[key]) == without_times(optimized[key]), (case['id'], seed, key)
            for key in ('routes', 'fallback_moves', 'total_moves'):
                assert ordinary[key] == optimized[key], (case['id'], seed, key)
            assert 0 < optimized['fallback_moves'] < optimized['total_moves']
            rows.append({'map': case['id'], 'seed': seed, 'order': list(order),
                         'seconds': {cid: raw['seconds'] for cid, raw in pair.items()},
                         'fallback_moves': optimized['fallback_moves'], 'trajectories_equal': True})
    write(path, {'protocol_sha256': sha(PLAN), 'fixed_iterations': plan['fixed_iterations'], 'rows': rows})
    print('Exact trajectory and fallback parity verified on eight map-seed pairs.', flush=True)


def summarize(records, cases, plan):
    collect = previous.bind(previous.summarize, OUT=OUT, PLAN=PLAN)
    report = collect(records, cases, plan)
    scores = report['scores']
    rows = defaultdict(list)
    for cid in (OLD, FAST):
        for row in records[cid]:
            rows[cid, row['identity']['map']].append(row['result']['hit_seconds'])
    assert all(len(r) == 2 for r in rows.values())
    t = {cid: np.array([np.mean(rows[cid, c['id']]) for c in cases]) for cid in (OLD, FAST)}
    direct = previous.runner.stats(t[FAST], base.bootstrap(cases, plan), t[OLD])
    fixed = read(OUT / 'smoke.json')['rows']
    smoke_ratio = np.mean([r['seconds'][FAST] for r in fixed]) / np.mean([r['seconds'][OLD] for r in fixed])
    valid = all(pilot.valid(scores[cid]) for cid in (OLD, FAST))
    report['implementation'] = {
        'time_ratio_to_original': direct,
        'speed_saving': 1 - direct['estimate'],
        'direction_confirmed': valid and direct['ci95'][1] < 1,
        'paired_24_iteration_time_ratio': float(smoke_ratio),
        'fixed_trajectory_pairs_exact': len(fixed),
    }
    report['qualified'] = [FAST] if FAST in report['qualified'] else []
    return report


def main():
    (OUT / 'screen' / 'references').mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            core = plan['execution_affinity']['windows_logical_processor']
            segmented.pinned.set_process_core(core)
            previous.previous.set_highqos()
            run = previous.bind(previous.run, OUT=OUT, PLAN=PLAN, DATA=DATA,
                                Measurements=Measurements, smoke=smoke, summarize=summarize)
            print(f'Frozen overhead comparison. Power: {segmented.power_status()}.', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
