"""Freeze and independently compare the outputs of three zero-API search arms."""

from collections import Counter
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import c_shared_refinement_equal_budget as previous
from final_archive import Evaluation, freeze
from pilot import hypervolume


last, refine = previous.last, previous.refine
search, segmented, pilot, base, runner = previous.search, previous.segmented, previous.pilot, previous.base, previous.runner
read, write, sha, bind, stop = previous.read, previous.write, previous.sha, previous.bind, previous.stop
ARMS = ('GEN', 'SO', 'PARETO')
REPS = ('pair1', 'pair2', 'pair3')
OUT = previous.OUT.parent / '20261206_三组冻结产出_零API同场小试'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_三组冻结产出零API同场小试_20261206.txt')


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    prior = read(previous.PLAN)
    base.timing.verify(prior)
    assert read(previous.OUT / 'state.json')['status'] == 'completed'
    assert prior['configs'][prior['controls'][search.REF]]['refine_at'] == 1.5
    masks = {'smoke': 1, **dict.fromkeys(REPS, 2), 'holdout': 3}
    maps = base.timing.datasets(DATA, masks, 9326126000)
    with np.load(DATA, allow_pickle=False) as archive:
        fingerprints = {k: base.fingerprint(archive[k]) for k in archive.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 40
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
    rng = random.Random(2046120601)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(base.DIST, masks[stage])
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['order_index'] = j
            case['solver_seeds'] = [2046120700 + 100*i + 2*j + k for k in range(2 if stage == 'holdout' else 1)]
    locked = [Path(__file__), DESIGN, DATA, previous.PLAN, previous.OUT / 'summary.json',
              previous.OUT / '计时验收.json', Path(sys.modules[hypervolume.__module__].__file__),
              Path(sys.modules[freeze.__module__].__file__)]
    cap = prior['deadlines']['5.09s']
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}},
            'maps': maps, 'arms': list(ARMS), 'search_seeds': dict(zip(REPS, range(2046120801, 2046120804))),
            'evaluations_per_arm': 8, 'nomination_limit': 2, 'bootstrap_seed': 2046120812,
            'bootstrap_draws': 4000, 'volume_reference': [0., cap], 'volume_scale': [100., cap],
            'deduplicated_against': list(map(str, sorted(history))), 'api_calls': 0}
    write(PLAN, plan)
    return plan


class Measurements(refine.Measurements):
    def block(self, folder, case, seed, order, configs):
        if len(case['solver_seeds']) == 1 and len(order) in (2, 4):
            shift = case['order_index'] % len(order)
            order = order[shift:] + order[:shift]
        return super().block(folder, case, seed, order, configs)


def development(folder, name, meter, plan):
    cases = plan['maps'][name]
    lookup = {c['id']: c for c in cases}
    controls = list(plan['controls'].values())
    configs = dict(plan['configs'])
    start = plan['controls'][search.REF]
    histories = {arm: [start] for arm in ARMS}
    records = meter.evaluate(folder, cases, controls, configs, 0)
    scores = pilot.metrics(pilot.metric_rows(records, lookup), controls)
    assert all(pilot.valid(scores[c]) for c in controls)
    rounds = []
    for step in range(1, plan['evaluations_per_arm'] + 1):
        stop()
        parents = {'GEN': [start], **{a: pilot.choose(a, histories[a], scores) for a in ARMS[1:]}}
        proposals = {
            a: previous.mutate({cid: configs[cid] for cid in parents[a]}, set(histories[a]) | set(controls),
                               plan['search_seeds'][name], step, plan)
            for a in ARMS
        }
        assert len({(p['branch'], p['refinement_flipped']) for p in proposals.values()}) == 1
        info = {'step': step, 'parents': parents, 'proposals': proposals}
        path = folder / f'round_{step:02}_proposals.json'
        if path.exists():
            assert read(path) == info
        else:
            write(path, info)
        unseen = []
        for arm, proposal in proposals.items():
            cid = proposal['id']
            assert configs.setdefault(cid, proposal['spec']) == proposal['spec']
            histories[arm].append(cid)
            if cid not in records and cid not in unseen:
                unseen.append(cid)
        if unseen:
            extra = meter.evaluate(folder, cases, unseen, configs, step + REPS.index(name))
            records.update(extra)
            scores.update(pilot.metrics(pilot.metric_rows(extra, lookup), unseen))
        rounds.append(info)
        write(OUT / 'state.json', {'status': 'running', 'stage': 'development', 'pair': name,
                                   'round': step, 'rounds': plan['evaluations_per_arm'], 'api_calls': 0})
        print(f'{name}: {step}/{plan["evaluations_per_arm"]} three-arm rounds accepted.', flush=True)

    all_rows = pilot.metric_rows(records, lookup)
    assert len(all_rows) == len(records) * len(cases) == len(list((folder / 'raw').glob('*.json')))
    runner.csv_atomic(folder / 'per_seed.csv', all_rows)
    finalists, seconds = {}, {}
    for arm, history in histories.items():
        new = history[1:]
        assert len(new) == len(set(new)) == plan['evaluations_per_arm']
        valid = [Evaluation(cid, scores[cid]['Q'], scores[cid]['T']) for cid in new if pilot.valid(scores[cid])]
        finalists[arm] = freeze(valid, capacity=plan['nomination_limit'])['selected']
        seconds[arm] = sum(row['result']['seconds'] for cid in new for row in records[cid])
    experiments = set(records) - set(controls)
    return {'histories': histories, 'scores': scores, 'rounds': rounds, 'finalists': finalists,
            'configs': {cid: configs[cid] for cid in records},
            'unique_noncontrol_specs': len(experiments),
            'solve_seconds_by_arm': seconds,
            'measured_new_solve_seconds': sum(row['result']['seconds'] for cid in experiments for row in records[cid])}


def lock_finalists(dev, plan):
    sets = {tag: result['finalists'] for tag, result in dev.items()}
    specs = {}
    for tag, group in sets.items():
        for ids in group.values():
            assert len(ids) <= plan['nomination_limit']
            for cid in ids:
                spec = dev[tag]['configs'][cid]
                assert cid == pilot.identifier(spec) and specs.setdefault(cid, spec) == spec
    selection = {'protocol_sha256': sha(PLAN), 'development_sha256': sha(OUT / 'development_summary.json'),
                 'groups': sets, 'configs': specs}
    path = OUT / 'frozen_finalists.json'
    if path.exists():
        assert read(path) == selection
    else:
        write(path, selection)
    return selection


def independent(folder, meter, plan, chosen):
    cases = plan['maps']['holdout']
    controls = list(plan['controls'].values())
    configs = {**plan['configs'], **chosen['configs']}
    ids = [*controls, *sorted(chosen['configs'])]
    records = meter.evaluate(folder, cases, ids, configs, 0)
    rows = pilot.metric_rows(records, {c['id']: c for c in cases})
    assert len(rows) == len(ids) * len(cases) * 2 == len(list((folder / 'raw').glob('*.json')))
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    scores = pilot.metrics(rows, ids)
    assert all(pilot.valid(scores[c]) for c in controls)
    points = {cid: np.array([[np.mean([r[k] for r in rows if r['candidate'] == cid and r['map'] == case['id']])
                              for k in ('Q', 'T')] for case in cases])
              for cid in ids if pilot.valid(scores[cid])}
    # The existing hypervolume helper uses a reference ceiling of 1.5 in scaled coordinates.
    span = np.asarray(plan['volume_scale'])
    low = np.asarray(plan['volume_reference']) - 1.5 * span
    draws = base.bootstrap(cases, plan)
    maps = np.array(list(points.values()))
    index = {cid: i for i, cid in enumerate(points)}
    samples = maps[:, draws, :].mean(axis=2).transpose(1, 0, 2)
    empirical = maps.mean(axis=1)
    baseline_indices = [index[cid] for cid in controls]

    def volume(matrix, idx):
        return hypervolume(matrix[idx], low, span)

    baseline = volume(empirical, baseline_indices)
    differences = {}
    for rep, groups in chosen['groups'].items():
        arm_idx = {a: [*baseline_indices, *(index[c] for c in groups[a] if c in index)] for a in ARMS}
        incremental = {a: volume(empirical, arm_idx[a]) - baseline for a in ARMS}
        pairwise = {}
        for ref in ('GEN', 'SO'):
            values = [volume(m, arm_idx['PARETO']) - volume(m, arm_idx[ref]) for m in samples]
            pairwise[ref] = {'estimate': incremental['PARETO'] - incremental[ref],
                             'map_bootstrap_ci95': np.quantile(values, [.025, .975]).tolist()}
        differences[rep] = {'incremental_hypervolume': incremental, 'pareto_minus': pairwise}
    across = {ref: {'mean': float(np.mean([v['pareto_minus'][ref]['estimate'] for v in differences.values()])),
                    'positive_repeats': sum(v['pareto_minus'][ref]['estimate'] > 1e-12 for v in differences.values())}
              for ref in ('GEN', 'SO')}
    return {'measurement_count': len(rows), 'scores': scores, 'fixed_hypervolume': baseline,
            'by_repeat': differences, 'across_repeats': across,
            'failed_candidates': [c for c in ids if not pilot.valid(scores[c])]}


def report(summary):
    rows = ['# 三组冻结产出零 API 同场小试', '',
            '每组做 3 个搜索重复，每个重复评估 8 个新配置，最终用同一规则最多冻结两个端点。', '',
            f"三组共 {summary['evaluation_slots']} 个评估名额，实际测量 {summary['new_trials']} 条去重新候选计时。",
            f"独立图上完成 {summary['holdout']['measurement_count']} 条计时，全程零 API。", '',
            '| 重复 | 普通生成增量 | 质量单目标增量 | 质量速度双目标增量 | 双目标－普通生成 | 双目标－质量单目标 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for rep, stats in summary['holdout']['by_repeat'].items():
        v = stats['incremental_hypervolume']
        d = stats['pareto_minus']
        rows.append(f"| {rep} | {v['GEN']:.6f} | {v['SO']:.6f} | {v['PARETO']:.6f} | {d['GEN']['estimate']:+.6f} | {d['SO']['estimate']:+.6f} |")
    rows.extend(['', '增量均相对于同一个四参照池，按固定尺度计算。地图重抽样区间、候选指标和失败记录见 summary.json。',
                 '三个搜索重复用于观察收益方向和波动。模型调用费用不涉及本轮。', ''])
    (OUT / '结论.md').write_text('\n'.join(rows), encoding='utf-8')


def run(plan):
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        report(read(OUT / 'summary.json'))
        return
    began = time.perf_counter()
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    calibrated = bind(last.calibrated, OUT=OUT, PLAN=PLAN)
    acceptance = bind(previous.validate, OUT=OUT, PLAN=PLAN, DATA=DATA)
    if not status.exists():
        write(status, {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
    try:
        with np.load(DATA, allow_pickle=False) as archive, np.load(search.calibration.previous.DATA, allow_pickle=False) as sentinel:
            acceptance(sentinel, aco, plan)
            meter = Measurements(archive, plan, solve, aco, models)
            dev = {}
            for rep in REPS:
                dev[rep] = calibrated(rep, lambda folder: development(folder, rep, meter, plan), sentinel, aco, plan)
            write(OUT / 'development_summary.json', dev)
            selected = lock_finalists(dev, plan)
            write(status, {'status': 'running', 'stage': 'holdout', 'candidates': len(selected['configs']) + 4, 'api_calls': 0})
            print(f"All three arms frozen; {len(selected['configs'])} distinct new finalists. Holdout opened.", flush=True)
            confirmed = calibrated('holdout', lambda folder: independent(folder, meter, plan, selected), sentinel, aco, plan)
        summary = {'protocol_sha256': sha(PLAN), 'evaluation_slots': len(REPS) * len(ARMS) * plan['evaluations_per_arm'],
                   'new_trials': sum(v['unique_noncontrol_specs'] * 8 for v in dev.values()),
                   'solve_seconds_by_repeat': {k: v['solve_seconds_by_arm'] for k, v in dev.items()},
                   'measured_new_solve_seconds': sum(v['measured_new_solve_seconds'] for v in dev.values()),
                   'holdout': confirmed, 'api_calls': 0}
        write(OUT / 'summary.json', summary)
        report(summary)
        write(status, {'status': 'completed', 'stage': 'holdout', 'development_pairs': len(REPS), 'api_calls': 0})
        print('Three-arm independent comparison complete.', flush=True)
    except InterruptedError as exc:
        write(status, {**read(status), 'status': 'paused', 'reason': str(exc)})
        print(f'Paused: {exc}', flush=True)
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter() - began})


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
            refine.screen.previous.set_highqos()
            print(f'Frozen three-arm protocol. Power: {segmented.power_status()}', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
