"""Compare paired parent-selection policies with the same confirmed refinement."""

from collections import Counter
import msvcrt
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import c_fast_refinement_transfer as transfer


last, refine = transfer.last, transfer.previous
search, segmented, pilot, base, runner = last.search, last.segmented, last.pilot, last.base, last.runner
read, write, sha, bind, stop = last.read, last.write, last.sha, last.bind, last.stop
REPS, CORE = last.REPS, last.CORE
OUT = transfer.OUT.parent / '20261206_共享提前精修_零API等预算搜索'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_共享提前精修零API等预算搜索_20261206.txt')


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    source_plan = read(transfer.PLAN)
    base.timing.verify(source_plan)
    state = read(transfer.OUT / 'state.json')
    assert state['status'] == 'completed' and state['recommended_for_search']
    assert state['selected'] == 'light_refine'
    frozen = read(transfer.OUT / 'frozen_refinement.json')
    report = read(transfer.OUT / 'summary.json')
    assert frozen['protocol_sha256'] == report['protocol_sha256'] == sha(transfer.PLAN)
    assert frozen['screen_sha256'] == sha(transfer.OUT / 'screen_summary.json')
    assert report['holdout']['comparisons']['light_refine']['quality_confirmed']
    start = frozen['config']
    assert start == source_plan['configs']['light_refine'] and start['refine_at'] == 1.5
    start_id = pilot.identifier(start)
    source_controls = source_plan['controls']
    controls = {**source_controls, 'original_light': source_controls[search.REF]}
    controls[search.REF] = start_id
    configs = {k: v for k, v in source_plan['configs'].items() if k not in source_plan['modes']}
    configs[start_id] = start
    assert len(set(controls.values())) == 4
    assert all(pilot.identifier(configs[cid]) == cid for cid in controls.values())

    sizes = {'smoke': 1, **dict.fromkeys(REPS, 2), 'holdout': 6}
    maps = base.timing.datasets(DATA, sizes, 9226126000)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {k: base.fingerprint(archive[k]) for k in archive.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 60
    history = {Path(p).resolve() for p in source_plan['deduplicated_against']}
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
    rng = random.Random(2036120601)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(base.DIST, sizes[stage])
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [2036120700 + 100*i + 2*j + k for k in range(2 if stage == 'holdout' else 1)]
    locked = [Path(__file__), DESIGN, DATA, Path(last.__file__), Path(refine.__file__),
              Path(transfer.__file__), transfer.PLAN, transfer.OUT / 'summary.json',
              transfer.OUT / 'screen_summary.json', transfer.OUT / 'frozen_refinement.json',
              transfer.OUT / '计时验收.json']
    mutation = {**source_plan['mutation'], 'refinement_flip_probability': .25, 'refine_at': 1.5}
    plan = {**source_plan, 'files': {**source_plan['files'], **{str(p): sha(p) for p in locked}},
            'maps': maps, 'controls': controls, 'configs': configs, 'mutation': mutation,
            'evaluations_per_arm': 16, 'search_seeds': dict(zip(REPS, range(2036120801, 2036120805))),
            'bootstrap_seed': 2036120812, 'deduplicated_against': list(map(str, sorted(history))),
            'api_calls': 0}
    write(PLAN, plan)
    return plan


def mutate(parents, seen, seed, step, plan):
    rules = plan['mutation']
    rng = random.Random(seed * 100 + step)
    branch = rng.choices(list(rules['branches']), weights=rules['branches'].values())[0]
    flip = rng.random() < rules['refinement_flip_probability']
    ids = sorted(parents)
    for draw in range(1, rules['max_draws_per_round'] + 1):
        parent_id = rng.choice(ids)
        parent = parents[parent_id]
        spec = dict(parent)
        key = rng.choice(pilot.PARAMS)
        low, high = rules['bounds'][key]
        radius = (high - low) * rules['local_continuous_fraction']
        delta = rng.choice((-1, 1)) if key == 'k' else rng.uniform(-radius, radius)
        spec[key] = min(high, max(low, spec[key] + delta))
        if branch == 'width':
            spec['amount'] = rng.choice([w for w in rules['widths'] if w != spec['amount']])
        if branch == 'repair':
            option = rng.choice(('repair_steps', 'pairs_per_repair'))
            spec[option] = next(v for v in rules['discrete'][option] if v != spec[option])
        normalized = {**pilot.normalize(spec, rules), 'implementation': 'cached_near',
                      'mode': 'near_list', 'amount': spec['amount']}
        if ('refine_at' in parent) != flip:
            normalized['refine_at'] = rules['refine_at']
        cid = pilot.identifier(normalized)
        if normalized[key] != parent[key] and cid not in seen:
            return {'id': cid, 'spec': normalized, 'branch': branch, 'mutated_parent': parent_id,
                    'refinement_flipped': flip, 'draws': draw}
    raise RuntimeError(f'Could not generate an unseen proposal in round {step}')


def validate(_archive, aco, plan):
    path = OUT / 'acceptance.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    stop()
    start = plan['controls'][search.REF]
    parents = {start: plan['configs'][start]}
    ref = {'baseline': 1., 'target': 0.}
    samples, branches = {}, set()
    for seed in plan['search_seeds'].values():
        seen = set(plan['controls'].values())
        for step in range(1, 17):
            proposal = mutate(parents, seen, seed, step, plan)
            assert proposal == mutate(parents, seen, seed, step, plan)
            seen.add(proposal['id'])
            branches.add(proposal['branch'])
            spec = proposal['spec']
            samples['refine_at' in spec] = spec
            assert proposal['refinement_flipped'] == ('refine_at' not in spec)
    assert branches == set(plan['mutation']['branches']) and set(samples) == {True, False}
    with np.load(DATA, allow_pickle=False) as archive:
        for ex in plan['maps']['smoke']:
            points, seed = archive[ex['id']], ex['solver_seeds'][0]
            assert base.fingerprint(points) == ex['coordinate_sha256']
            for cid in plan['controls'].values():
                result = refine.trajectory(points, seed, plan['configs'][cid], aco, ref, plan, fixed=8)
                assert len(result['trace']) == 8 and not result['algorithm_error']
        ex = plan['maps']['smoke'][0]
        points, seed = archive[ex['id']], ex['solver_seeds'][0]
        for mode, spec in samples.items():
            result = refine.trajectory(points, seed, spec, aco, ref, plan)
            assert not result['algorithm_error'] and result['events']
            if mode:
                assert result['refinement']
                refine.check_phase(result, spec['refine_at'], plan['deadlines']['2s'])
            else:
                assert not any(e['source'] == 'refine' for e in result['events'])
    write(path, {'protocol_sha256': sha(PLAN), 'fixed_controls': 4, 'smoke_maps': 4,
                 'deterministic_branches': sorted(branches), 'shared_modes': ['on', 'off']})
    print('Acceptance passed: four fixed controls, shared deterministic proposals, refinement on and off.', flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            prepare()
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            segmented.pinned.set_process_core(CORE)
            transfer.screen.previous.set_highqos()
            calibrated = bind(last.calibrated, OUT=OUT, PLAN=PLAN)
            confirm = bind(last.confirm, OUT=OUT, PLAN=PLAN, calibrated=calibrated)
            paired = bind(search.search_pair, OUT=OUT, mutate=mutate, stop=stop)
            execute = bind(search.run, OUT=OUT, PLAN=PLAN, DATA=DATA, prepare=prepare,
                           validate=validate, Measurements=refine.Measurements, calibrated=calibrated,
                           search_pair=paired, confirm=confirm)
            print(f'Frozen shared-refinement search protocol. Power: {segmented.power_status()}', flush=True)
            state = OUT / 'state.json'
            if not state.exists():
                write(state, {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
            execute(resume=True)
            if read(state)['status'] == 'completed':
                bind(last.report, OUT=OUT, PLAN=PLAN)()
                output = OUT / '结论.md'
                body = output.read_text(encoding='utf-8')
                body = body.replace('轻量近邻强起点零 API 等预算搜索', '共享提前精修零 API 等预算搜索')
                body = body.replace('轻量版 24 近邻起点', '轻量版 24 近邻加 1.50 秒精修起点')
                output.write_text(body, encoding='utf-8')
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
