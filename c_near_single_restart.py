"""Compare a continuous TSP400 solve with one pheromone reset."""

from collections import Counter
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import c_near_repair_feedback as previous


last, overhead, screen = previous.last, previous.overhead, previous.screen
search, segmented, pilot, base, runner = previous.search, previous.segmented, previous.pilot, previous.base, previous.runner
read, write, sha, bind, stop = previous.read, previous.write, previous.sha, previous.bind, previous.stop
OUT = previous.OUT.parent / '20261205_轻量近邻一次重启_零API筛选'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_轻量近邻一次重启与等成本准备_20261205.txt')
STAGES = previous.BATCHES
RESTARTS = {'restart_12': 12, 'restart_24': 24}


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    if 'restart_after' not in spec:
        return overhead.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)

    restart_after = spec['restart_after']
    resets = []

    class RestartACO(aco):
        completed_iterations = 0

        def run(self, n_iterations):
            assert n_iterations == 1
            if restart_after and self.completed_iterations == restart_after:
                started = time.perf_counter()
                if fixed is not None:
                    random_state = torch.random.get_rng_state()
                    best = self.shortest_path.clone()
                    lowest = float(self.lowest_cost)
                    assert torch.any(self.pheromone != 1)
                self.pheromone.fill_(1)
                resets.append({'after_iteration': self.completed_iterations,
                               'duration': time.perf_counter() - started})
                if fixed is not None:
                    assert torch.all(self.pheromone == 1)
                    assert torch.equal(random_state, torch.random.get_rng_state())
                    assert torch.equal(best, self.shortest_path) and lowest == float(self.lowest_cost)
            cost = super().run(n_iterations)
            self.completed_iterations += 1
            return cost

    outcome = overhead.trajectory(points, seed, spec, RestartACO, ref, plan, fixed=fixed)
    return {**outcome, 'resets': resets}


class Measurements(last.Measurements):
    timed_block = bind(pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    prior = read(previous.PLAN)
    base.timing.verify(prior)
    earlier = read(previous.OUT / 'summary.json')
    assert read(previous.OUT / 'state.json')['status'] == 'completed' and earlier['selected'] is None
    controls = prior['controls']
    start = prior['configs'][controls[search.REF]]
    assert start['implementation'] == 'cached_near' and start['amount'] == 24
    configs = {k: v for k, v in prior['configs'].items() if k not in prior['modes']}
    configs.update({key: {**start, 'restart_after': after} for key, after in RESTARTS.items()})

    masks = {'smoke': 1, **dict.fromkeys(STAGES, 1), 'holdout': 6}
    maps = base.timing.datasets(DATA, masks, 8926125000)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {k: base.fingerprint(archive[k]) for k in archive.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 44
    history = {Path(p).resolve() for p in prior['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(x) in fresh for x in points.reshape(-1, 400, 2)), path
    rng = random.Random(2006120501)
    for i, (stage, group) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in group) == dict.fromkeys(base.DIST, masks[stage])
        rng.shuffle(group)
        for j, case in enumerate(group):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [2006120600 + 100*i + 2*j + k for k in range(1 if stage == 'smoke' else 2)]
    locked = [Path(__file__), Path(previous.__file__), DATA, DESIGN, previous.PLAN,
              previous.OUT / 'summary.json', previous.OUT / '计时验收.json']
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}}, 'maps': maps,
            'batches': list(STAGES), 'configs': configs, 'modes': list(RESTARTS),
            'bootstrap_seed': 2006120712, 'deduplicated_against': list(map(str, sorted(history))),
            'api_calls': 0}
    write(PLAN, plan)
    return plan


def smoke(archive, aco, plan):
    checkpoint = OUT / 'acceptance.json'
    if checkpoint.exists():
        assert read(checkpoint)['protocol_sha256'] == sha(PLAN)
        return
    start = plan['configs'][plan['controls'][search.REF]]
    ref = {'baseline': 1., 'target': 0.}
    maps = []
    for case in plan['maps']['smoke']:
        stop()
        points, seed = archive[case['id']], case['solver_seeds'][0]
        assert base.fingerprint(points) == case['coordinate_sha256']
        original = overhead.trajectory(points, seed, start, aco, ref, plan, fixed=32)
        disabled = trajectory(points, seed, {**start, 'restart_after': 0}, aco, ref, plan, fixed=32)
        assert len(original['trace']) == 32 and not original['algorithm_error']
        assert not disabled['resets'] and not disabled['algorithm_error']
        for field in ('trace', 'events', 'repairs'):
            assert overhead.without_times(original[field]) == overhead.without_times(disabled[field])
        for field in ('routes', 'fallback_moves', 'total_moves'):
            assert original[field] == disabled[field]
        for cid, after in RESTARTS.items():
            result = trajectory(points, seed, plan['configs'][cid], aco, ref, plan, fixed=32)
            assert not result['algorithm_error'] and len(result['trace']) == 32
            assert [r['after_iteration'] for r in result['resets']] == [after]
            assert overhead.without_times(result['trace'][:after]) == overhead.without_times(original['trace'][:after])
            prefix = lambda r: overhead.without_times([e for e in r['events'] if e['iteration'] <= after])
            assert prefix(result) == prefix(original) and prefix(result)
            assert all(result['routes'][e['route_key']] == original['routes'][e['route_key']] for e in prefix(result))
            assert result['events'][-1]['objective'] <= prefix(original)[-1]['objective']
        maps.append({'map': case['id'], 'seed': seed, 'disabled_parity': True,
                     'verified_resets': sorted(RESTARTS.values())})
    write(checkpoint, {'protocol_sha256': sha(PLAN), 'fixed_iterations': 32, 'maps': maps})
    print('Acceptance passed: frozen parity, exact reset points, RNG and published routes preserved.', flush=True)


def screen_run(meter, plan):
    target = OUT / 'screen_summary.json'
    if target.exists():
        result = read(target)
        assert result['protocol_sha256'] == sha(PLAN)
        return result
    ids = [*plan['controls'].values(), *RESTARTS]
    records = {cid: [] for cid in ids}
    cases = []
    for i, stage in enumerate(STAGES):
        write(OUT / 'state.json', {'status': 'running', 'stage': 'screen',
                                   'completed_batches': i, 'api_calls': 0})
        group = plan['maps'][stage]
        measured = meter.evaluate(OUT / 'screen', group, ids, plan['configs'], 8*i)
        for cid, rows in measured.items():
            records[cid].extend(rows)
        cases.extend(group)
        print(f'{stage}: accepted {sum(map(len, measured.values()))} timings.', flush=True)
    summarize = bind(screen.summarize, OUT=OUT, PLAN=PLAN)
    result = summarize(records, cases, plan)
    mechanisms = {}
    for cid, after in RESTARTS.items():
        trials = [row['result'] for row in records[cid]]
        timings = []
        prior_hits = 0
        for trial in trials:
            assert len(trial['resets']) <= 1
            if trial['resets']:
                assert trial['resets'][0]['after_iteration'] == after
                timings.append(trial['resets'][0]['duration'])
            hit = trial['hit_event']
            prior_hits += bool(hit and hit['iteration'] <= after)
        mechanisms[cid] = {'executed_resets': len(timings), 'hits_before_reset': prior_hits,
                           'mean_reset_seconds': float(np.mean(timings)) if timings else None}
    result['restart_mechanism'] = mechanisms
    write(target, result)
    return result


def freeze(report, plan):
    def score(cid):
        data = report['comparisons'][cid]
        point = data['point']
        ratios = {'quality': point['quality_gain_pp'] / plan['confirm_thresholds']['quality_pp'],
                  'speed': point['speed_saving'] / plan['confirm_thresholds']['speed_saving']}
        return max(ratios[d] for d in data['directions'])

    selected = min(report['qualified'], key=lambda cid: (-score(cid), RESTARTS[cid]), default=None)
    frozen = {'protocol_sha256': sha(PLAN), 'screen_sha256': sha(OUT / 'screen_summary.json'),
              'selected': selected, 'config': plan['configs'][selected] if selected else None}
    path = OUT / 'frozen_restart.json'
    if path.exists():
        assert read(path) == frozen
    else:
        write(path, frozen)
    return selected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            segmented.pinned.set_process_core(last.CORE)
            screen.previous.set_highqos()
            print(f'Frozen reset protocol. Power: {segmented.power_status()}', flush=True)
            execute = bind(previous.run, OUT=OUT, PLAN=PLAN, DATA=DATA, Measurements=Measurements,
                           smoke=smoke, screen_run=screen_run, freeze=freeze)
            execute(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
