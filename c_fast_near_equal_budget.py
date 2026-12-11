"""Run the zero-API equal-budget pilot from the frozen fast 24-neighbor solver."""

from collections import Counter, defaultdict
import msvcrt
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import c_near_list_overhead as previous


search, segmented, pilot, base = previous.search, previous.segmented, previous.pilot, previous.base
runner = search.runner
bind = previous.previous.bind
read, write, sha = search.read, search.write, search.sha
stop = previous.previous.stop
REPS, ARMS = search.REPS, search.ARMS
OUT = previous.OUT.parent / '20261205_轻量近邻强起点_零API等预算搜索'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_轻量近邻强起点零API等预算搜索_20261205.txt')
CORE = 6


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    last = read(previous.PLAN)
    base.timing.verify(last)
    state = read(previous.OUT / 'state.json')
    assert state['status'] == 'completed' and state['qualified'] == [previous.FAST]
    assert read(previous.OUT / 'summary.json')['implementation']['direction_confirmed']
    confirmed_timing = previous.OUT / '计时验收.json'
    assert len(read(confirmed_timing)) == 4
    spec = last['configs'][previous.FAST]
    assert spec['amount'] == 24 and spec['implementation'] == 'cached_near'
    controls = {**last['screen_controls'], 'original_double_repair': last['screen_controls'][search.REF]}
    start_id = pilot.identifier(spec)
    controls[search.REF] = start_id
    configs = {cid: (spec if cid == start_id else last['configs'][cid]) for cid in controls.values()}
    assert len(configs) == 4 and all(pilot.identifier(s) == cid for cid, s in configs.items())
    timing_ids = set(last['controls'].values())
    assert timing_ids <= configs.keys()

    sizes = {'smoke': 1, **dict.fromkeys(REPS, 2), 'holdout': 6}
    maps = base.timing.datasets(DATA, sizes, 8726125000)
    with np.load(DATA, allow_pickle=False) as dataset:
        fingerprints = {k: base.fingerprint(dataset[k]) for k in dataset.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 60
    history = {Path(p).resolve() for p in last['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as dataset:
            for key in dataset.files:
                try:
                    points = dataset[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in points.reshape(-1, 400, 2)), path
    rng = random.Random(1986120501)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(base.DIST, sizes[stage])
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [1986120600 + 100*i + 2*j + k for k in range(2 if stage == 'holdout' else 1)]

    rules = {k: last['mutation'][k] for k in ('bounds', 'local_continuous_fraction', 'max_draws_per_round')}
    rules.update(
        discrete={'near': [True], 'neighbors': [spec['neighbors']], 'far_multiplier': [spec['far_multiplier']],
                  'repair_steps': [1, 2], 'pairs_per_repair': [128, 256]},
        widths=[16, 20, 24, 28, 32],
        branches={'construction': .50, 'width': .30, 'repair': .20},
    )
    locked = [Path(__file__), DESIGN, DATA, Path(search.__file__), Path(segmented.__file__),
              previous.PLAN, previous.OUT / 'summary.json', confirmed_timing]
    plan = {**last, 'files': {**last['files'], **{str(p): sha(p) for p in locked}},
            'maps': maps, 'controls': controls, 'timing_controls': last['controls'],
            'configs': configs, 'mutation': rules, 'evaluations_per_arm': 16,
            'search_seeds': dict(zip(REPS, range(1986120701, 1986120705))),
            'bootstrap_seed': 1986120712, 'deduplicated_against': list(map(str, sorted(history))),
            'api_calls': 0}
    write(PLAN, plan)
    return plan


def mutate(parents, seen, seed, step, plan):
    rules = plan['mutation']
    rng = random.Random(seed * 100 + step)
    branch = rng.choices(list(rules['branches']), weights=rules['branches'].values())[0]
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
            spec[option] = next(value for value in rules['discrete'][option] if value != spec[option])
        normalized = {**pilot.normalize(spec, rules), 'implementation': 'cached_near',
                      'mode': 'near_list', 'amount': spec['amount']}
        cid = pilot.identifier(normalized)
        if normalized[key] != parent[key] and cid not in seen:
            return {'id': cid, 'spec': normalized, 'branch': branch, 'mutated_parent': parent_id, 'draws': draw}
    raise RuntimeError(f'Could not generate an unseen proposal in round {step}')


class Measurements(segmented.Measures):
    timed_block = bind(pilot.Measurements.block, trajectory=previous.trajectory, stopped=stop)

    def block(self, folder, case, seed, order, configs):
        stop()
        return self.timed_block(folder, case, seed, order, configs)

    def check(self, folder, label, archive):
        stop()
        location = folder / label
        location.mkdir(parents=True, exist_ok=True)
        power = location / 'power.json'
        if not power.exists():
            write(power, segmented.power_status())
        benchmark = {**self.plan, 'controls': self.plan['timing_controls']}
        return search.sentinel(location, archive, self.aco, benchmark)['passed']


def validate(_archive, aco, plan):
    path = OUT / 'acceptance.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    stop()
    start = plan['controls'][search.REF]
    ref = {'baseline': 1., 'target': 0.}
    branches = {}
    for seed in plan['search_seeds'].values():
        parents = {start: plan['configs'][start]}
        seen = set(plan['configs'])
        for step in range(1, 17):
            proposal = mutate(parents, seen, seed, step, plan)
            assert proposal == mutate(parents, seen, seed, step, plan)
            seen.add(proposal['id'])
            branches[proposal['branch']] = proposal['spec']
    assert set(branches) == set(plan['mutation']['branches'])
    trials = {**plan['configs'], **{pilot.identifier(s): s for s in branches.values()}}
    with np.load(DATA, allow_pickle=False) as dataset:
        for example in plan['maps']['smoke']:
            points = dataset[example['id']]
            seed = example['solver_seeds'][0]
            assert base.fingerprint(points) == example['coordinate_sha256']
            for spec in trials.values():
                result = previous.trajectory(points, seed, spec, aco, ref, plan, fixed=8)
                assert not result['algorithm_error'] and len(result['trace']) == 8
                assert all(r['evaluated'] == spec['pairs_per_repair'] for r in result['repairs'])
                if spec.get('implementation') == 'cached_near':
                    assert result['total_moves'] == 8 * plan['ants'] * 399
    write(path, {'protocol_sha256': sha(PLAN), 'fixed_configurations': len(trials),
                 'maps': 4, 'iterations': 8, 'mutation_branches': sorted(branches)})
    print('Acceptance passed: four new maps, all frozen controls, and three deterministic mutation branches.', flush=True)


def calibrated(stage, work, archive, aco, plan):
    root = OUT / stage
    root.mkdir(exist_ok=True)
    accepted = root / 'accepted.json'
    tag = {'stage': stage, 'protocol_sha256': sha(PLAN)}
    location = root / 'attempt_core06'
    location.mkdir(exist_ok=True)
    if accepted.exists():
        return search.load_block(accepted, tag)['result']
    result = work(location)
    receipts = sorted((location / 'segments').glob('*/accepted.json'))
    assert receipts
    search.save_block(accepted, {'identity': tag, 'result': result, 'logical_cpu': CORE,
                                 'segments': {p.parent.name: sha(p) for p in receipts}})
    return result


def independent(folder, meter, plan, configs, ids):
    cases = plan['maps']['holdout']
    rows = pilot.metric_rows(meter.evaluate(folder, cases, ids, configs, 0),
                             {c['id']: c for c in cases})
    assert len(rows) == 48 * len(ids) == len(list((folder / 'raw').glob('*.json')))
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    scores = pilot.metrics(rows, ids)
    controls = list(plan['controls'].values())
    assert all(pilot.valid(scores[cid]) for cid in controls)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['candidate'], row['map']].append(row)
    assert all(len(v) == 2 for v in grouped.values())
    draws = base.bootstrap(cases, plan)

    def series(cid, key):
        return np.array([np.mean([r[key] for r in grouped[cid, case['id']]]) for case in cases])

    comparisons = {}
    for cid in ids:
        if cid in controls:
            continue
        point = pilot.improvement(cid, scores, plan, 'confirm')
        if point is None:
            comparisons[cid] = {'practical_confirmed': False, 'failure': True}
            continue
        against = {control: {
            'quality_gain_pp': runner.stats(series(control, 'Q') - series(cid, 'Q'), draws),
            'time_ratio': runner.stats(series(cid, 'T'), draws, series(control, 'T')),
            'final_gap_loss_pp': runner.stats(series(cid, 'F') - series(control, 'F'), draws),
            'hit_delta_pp': runner.stats(100 * (series(cid, 'H') - series(control, 'H')), draws),
        } for control in controls}
        q_ok = point['q_pass'] and all(c['quality_gain_pp']['ci95'][0] > 0 for c in against.values())
        t_ok = point['s_pass'] and all(c['time_ratio']['ci95'][1] < 1 for c in against.values())
        comparisons[cid] = {'point': point, 'against_controls': against, 'quality_confirmed': q_ok,
                            'speed_confirmed': t_ok, 'practical_confirmed': q_ok or t_ok}
    return {'scores': scores, 'comparisons': comparisons, 'measurements': len(rows),
            'candidates': len(ids) - len(controls),
            'quality_ref': min(controls, key=lambda c: (scores[c]['Q'], c)),
            'speed_ref': min(controls, key=lambda c: (scores[c]['T'], c))}


def confirm(meter, archive, aco, plan, reps, dev_hash):
    nominees = {key: run['nominees'] for key, run in reps.items()}
    all_so = {cid for run in reps.values() for cid in run['histories']['SO']}
    exclusive = {p['PARETO']['id']: p['PARETO']['spec'] for p in nominees.values()
                 if p['PARETO'] and p['PARETO']['id'] not in all_so}
    divergent = sum(any(r['effective_divergence'] for r in run['rounds']) for run in reps.values())
    passed = divergent >= plan['divergence_gate'] and bool(exclusive)
    frozen = {'protocol_sha256': sha(PLAN), 'development_sha256': dev_hash, 'nominees': nominees,
              'effective_divergence_pairs': divergent, 'exclusive_nominees': sorted(exclusive),
              'holdout_allowed': passed}
    path = OUT / 'frozen_nominees.json'
    if path.exists():
        assert read(path) == frozen
    else:
        write(path, frozen)
    if not passed:
        print(f'Holdout gate not met: {divergent}/4 divergent pairs, {len(exclusive)} exclusive nominees.', flush=True)
        return frozen, None
    assert all(pilot.identifier(spec) == cid for cid, spec in exclusive.items())
    configs = {**plan['configs'], **exclusive}
    ids = [*plan['controls'].values(), *sorted(exclusive)]
    write(OUT / 'state.json', {'status': 'running', 'stage': 'holdout', 'candidates': len(ids), 'api_calls': 0})
    print(f'Frozen {len(exclusive)} exclusive nominees. Holdout opens on 24 new maps.', flush=True)
    result = calibrated('holdout', lambda folder: independent(folder, meter, plan, configs, ids),
                        archive, aco, plan)
    return frozen, result


def report():
    """Verify accepted timing receipts and write the completed pilot decision."""
    summary = read(OUT / 'summary.json')
    frozen = read(OUT / 'frozen_nominees.json')
    assert frozen['development_sha256'] == sha(OUT / 'development_summary.json')
    assert summary['protocol_sha256'] == frozen['protocol_sha256'] == sha(PLAN)
    stages = {}
    current = sha(PLAN)
    for stage in (*REPS, *(['holdout'] if summary['holdout'] else [])):
        folder = OUT / stage
        tag = {'stage': stage, 'protocol_sha256': current}
        parent = search.load_block(folder / 'accepted.json', tag)
        stages[stage] = {}
        for segment, expected in parent['segments'].items():
            receipt = folder / 'attempt_core06' / 'segments' / segment / 'accepted.json'
            assert sha(receipt) == expected
            identity = read(receipt)['row']['identity']
            assert identity['protocol_sha256'] == current
            record = search.load_block(receipt, identity)
            attempt = receipt.parent / f"attempt_{record['attempt']:02}"
            checks = {}
            for name in ('before', 'after'):
                result = attempt / name / 'result.json'
                assert read(result)['passed'] and sha(result) == record[name + '_sha256']
                checks[name] = sha(result)
            stages[stage][segment] = checks
    write(OUT / '计时验收.json', stages)

    approved = summary['recommend_formal_comparison']
    holdout = summary['holdout']
    lines = [
        '# 轻量近邻强起点零 API 等预算搜索',
        '',
        '两组共用轻量版 24 近邻起点、候选生成器、地图、求解种子与预算。质量单目标按 2 秒 gap 选父代，双目标同时看 2 秒 gap 与实际达标时间。',
        '',
        f"四对共 {summary['development_eval_slots']} 个评估名额。测得 {summary['development_new_trials']} 条新候选有效计时和 {summary['development_control_trials']} 条参照有效计时。全程零 API。",
        '',
        '| 搜索重复 | 有效分歧轮数 | 质量单目标提名 | 双目标提名 |',
        '| --- | ---: | --- | --- |',
    ]
    for rep, diff in summary['divergent_rounds'].items():
        p = frozen['nominees'][rep]
        codes = [(p[arm] or {}).get('id', '—')[:10] for arm in ARMS]
        lines.append(f"| {rep} | {diff} | {codes[0]} | {codes[1]} |")
    lines.extend(['',
                  f"{frozen['effective_divergence_pairs']}/4 对有有效分歧，双目标独有提名 {len(frozen['exclusive_nominees'])} 个。",
                  ''])
    if holdout:
        lines.extend([
            f"24 张独立地图的复验计时共 {holdout['measurements']} 条，质量与速度分别对同场最强固定参照计算。",
            '', '| 独有提名 | 2 秒质量改善（百分点） | 达标时间节省 | 通过 |',
            '| --- | ---: | ---: | --- |',
        ])
        for cid, c in holdout['comparisons'].items():
            point = c.get('point')
            gains = f"{point['quality_gain_pp']:+.4f} | {point['speed_saving']:+.2%}" if point else '— | —'
            status = '通过' if c['practical_confirmed'] else '未通过'
            lines.append(f"| {cid[:10]} | {gains} | {status} |")
    else:
        lines.append('开发结果未同时达到有效分歧与独有提名门槛，独立复验未开启。')
    lines.extend([
        '',
        ('本轮达到启动正式等预算 EoH 对照的预设条件。' if approved else
         '本轮未达到启动正式等预算 EoH 对照的预设条件。'),
        '',
        '完整指标、配对区间和判定见 summary.json。接受的计时校准见计时验收.json，每阶段的逐次数据见对应目录。',
        '',
    ])
    (OUT / '结论.md').write_text('\n'.join(lines), encoding='utf-8')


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
            previous.previous.previous.set_highqos()
            paired = bind(search.search_pair, OUT=OUT, mutate=mutate, stop=stop)
            execute = bind(search.run, OUT=OUT, PLAN=PLAN, DATA=DATA, prepare=prepare,
                           validate=validate, Measurements=Measurements, calibrated=calibrated,
                           search_pair=paired, confirm=confirm)
            print(f'Frozen equal-budget protocol. Power: {segmented.power_status()}', flush=True)
            if not (OUT / 'state.json').exists():
                write(OUT / 'state.json', {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
            execute(resume=True)
            if read(OUT / 'state.json')['status'] == 'completed':
                report()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
