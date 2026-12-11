"""Transfer the frozen 1.50-second refinement to the faster TSP400 constructor."""

from collections import Counter
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import c_near_early_refine as previous


last, overhead, screen = previous.last, previous.overhead, previous.screen
search, segmented, base, runner = previous.search, previous.segmented, previous.base, previous.runner
read, write, sha, bind, stop = previous.read, previous.write, previous.sha, previous.bind, previous.stop
OUT = previous.OUT.parent / '20261206_f34构造器提前精修_零API配对'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_f34构造器接入提前精修_20261206.txt')
STAGES = previous.STAGES
SWITCHES = {'light_refine': 1.5, 'fast_refine': 1.5}
PARENTS = {'light_refine': search.REF, 'fast_refine': 'prior_pareto'}
PRIORITY = ('fast_refine', 'light_refine')


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    prior = read(previous.PLAN)
    base.timing.verify(prior)
    assert read(previous.OUT / 'state.json')['status'] == 'completed'
    assert prior['controls']['prior_pareto'].startswith('f34c0223be')
    assert prior['controls']['prior_so'].startswith('c2cd1c7b8d')
    configs = {cid: spec for cid, spec in prior['configs'].items() if cid not in prior['modes']}
    for cid, group in PARENTS.items():
        spec = configs[prior['controls'][group]]
        assert spec['implementation'] == 'cached_near' and spec['near']
        configs[cid] = {**spec, 'refine_at': SWITCHES[cid]}
    assert configs['light_refine'] == prior['configs']['refine_150']

    masks = {'smoke': 1, **dict.fromkeys(STAGES, 1), 'holdout': 6}
    maps = base.timing.datasets(DATA, masks, 9126126000)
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
    rng = random.Random(2026120601)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(base.DIST, masks[stage])
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [2026120700 + 100*i + 2*j + k for k in range(1 if stage == 'smoke' else 2)]
    locked = [Path(__file__), Path(previous.__file__), DESIGN, DATA, previous.PLAN,
              previous.OUT / 'summary.json', previous.OUT / '计时验收.json']
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}}, 'maps': maps,
            'batches': list(STAGES), 'configs': configs, 'modes': list(SWITCHES),
            'primary_candidate': PRIORITY[0], 'required_direction': 'quality',
            'candidate_parents': {cid: prior['controls'][group] for cid, group in PARENTS.items()},
            'bootstrap_seed': 2026120812, 'deduplicated_against': list(map(str, sorted(history))),
            'api_calls': 0}
    write(PLAN, plan)
    return plan


def smoke(archive, aco, plan):
    output = OUT / 'acceptance.json'
    if output.exists():
        assert read(output)['protocol_sha256'] == sha(PLAN)
        return
    ref = {'baseline': 1., 'target': 0.}
    before = {'seconds': 1.999, 'objective': 5., 'source': 'raw'}
    after = {'seconds': 2.001, 'objective': 4., 'source': 'refine'}
    score_events = previous.pilot.frozen.prior.score_events
    assert score_events([before, after], [], ref)['snapshots']['2s'] == before

    def raw_prefix(rows):
        return [{k: v for k, v in r.items() if k not in ('seconds', 'pheromone_sha256')} for r in rows]

    checks = []
    for case in plan['maps']['smoke']:
        stop()
        points, seed = archive[case['id']], case['solver_seeds'][0]
        assert base.fingerprint(points) == case['coordinate_sha256']
        trials = {}
        for cid, parent in plan['candidate_parents'].items():
            expected = overhead.trajectory(points, seed, plan['configs'][parent], aco, ref, plan, fixed=64)
            disabled = previous.trajectory(points, seed, {**plan['configs'][cid], 'refine_at': None},
                                           aco, ref, plan, fixed=16)
            assert len(expected['trace']) == 64 and len(disabled['trace']) == 16
            assert not expected['algorithm_error'] and not disabled['algorithm_error']
            for key in ('trace', 'events', 'repairs'):
                prefix = [r for r in expected[key] if r['iteration'] <= 16]
                assert overhead.without_times(disabled[key]) == overhead.without_times(prefix)
            assert all(expected['routes'][k] == v for k, v in disabled['routes'].items())
            enabled = previous.trajectory(points, seed, plan['configs'][cid], aco, ref, plan)
            assert enabled['refinement'] and not enabled['algorithm_error']
            steps = previous.check_phase(enabled, SWITCHES[cid], plan['deadlines']['2s'])
            start = enabled['refinement']['started']
            traced = [r for r in enabled['trace'] if r['seconds'] <= start]
            assert raw_prefix(traced) == raw_prefix(expected['trace'][:len(traced)])
            timely = [e for e in enabled['events'] if e['seconds'] <= plan['deadlines']['2s']]
            assert enabled['snapshots']['2s'] == timely[-1]
            trials[cid] = {'parity_disabled': True, 'timed_prefix_matches_parent': True,
                           'start': start, 'published_refinements': len(steps)}
        checks.append({'map': case['id'], 'trials': trials})
    assert all(sum(row['trials'][cid]['published_refinements'] for row in checks) > 0 for cid in SWITCHES)
    write(output, {'protocol_sha256': sha(PLAN), 'late_event_cutoff_passed': True, 'maps': checks})
    print('Both constructor pairs passed trajectory parity, timed switch, and deadline scoring.', flush=True)


def freeze(report, plan):
    selected = next((cid for cid in PRIORITY if 'quality' in report['comparisons'][cid].get('directions', ())), None)
    frozen = {'protocol_sha256': sha(PLAN), 'screen_sha256': sha(OUT / 'screen_summary.json'),
              'selected': selected, 'config': plan['configs'][selected] if selected else None,
              'required_direction': 'quality'}
    output = OUT / 'frozen_refinement.json'
    if output.exists():
        assert read(output) == frozen
    else:
        write(output, frozen)
    return selected


def run(plan):
    path = OUT / 'state.json'
    if path.exists() and read(path)['status'] == 'completed':
        print('Refinement transfer already completed.', flush=True)
        return
    begin = time.perf_counter()
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    if not path.exists():
        write(path, {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            smoke(archive, aco, plan)
            meter = previous.Measurements(archive, plan, solve, aco, models)
            screen_run = bind(previous.screen_run, OUT=OUT, PLAN=PLAN, SWITCHES=SWITCHES)
            screening = screen_run(meter, plan)
            selected = freeze(screening, plan)
            holdout = None
            if selected:
                write(path, {'status': 'running', 'stage': 'holdout', 'selected': selected, 'api_calls': 0})
                print(f'{selected} passed screening. Independent holdout opened on 24 maps.', flush=True)
                ids = [*plan['controls'].values(), selected]
                holdout = last.independent(OUT / 'holdout', meter, plan, plan['configs'], ids)
        qualified = bool(holdout and holdout['comparisons'][selected].get('quality_confirmed'))
        result = {'protocol_sha256': sha(PLAN), 'screen': screening, 'selected': selected, 'holdout': holdout,
                  'recommended_for_search': qualified, 'api_calls': 0}
        write(OUT / 'summary.json', result)
        write(path, {'status': 'completed', 'screen_batches': 4, 'selected': selected,
                     'holdout_completed': holdout is not None, 'recommended_for_search': qualified, 'api_calls': 0})
        print(f'Refinement transfer complete. Recommended for search: {qualified}', flush=True)
    except InterruptedError as exc:
        write(path, {**read(path), 'status': 'paused', 'reason': str(exc)})
        print(f'Paused: {exc}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter() - begin})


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
            print(f'Frozen refinement transfer protocol. Power: {segmented.power_status()}', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
