"""Retest preregistered non-finalists alongside two prior frontier contributors."""

from collections import Counter, defaultdict
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import c_shared_refinement_three_arm_pilot as previous


last, refine = previous.last, previous.refine
search, segmented, pilot, base, runner = previous.search, previous.segmented, previous.pilot, previous.base, previous.runner
read, write, sha, bind, stop = previous.read, previous.write, previous.sha, previous.bind, previous.stop
OUT = previous.OUT.parent / '20261207_未入选候选独立补测_零API'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_未入选候选独立补测_20261207.txt')
FROZEN = OUT / 'frozen_retest.json'
ANCHORS = {'pair1': '2b163c34c0', 'pair3': '2a6f7712b2'}


def pick_specs(prior):
    dev_path, finals_path = previous.OUT / 'development_summary.json', previous.OUT / 'frozen_finalists.json'
    dev, old_frozen = read(dev_path), read(finals_path)
    assert old_frozen['protocol_sha256'] == sha(previous.PLAN)
    assert old_frozen['development_sha256'] == sha(dev_path)
    historical_finalists = old_frozen['configs']
    controls = list(prior['controls'].values())
    selected = set(controls) | set(historical_finalists)
    picks = {}

    def add(cid, pair, seat, dominators=None):
        outcome = dev[pair]
        spec = outcome['configs'][cid]
        assert cid == pilot.identifier(spec)
        picks[cid] = {'pair': pair, 'seat': seat, 'spec': spec, 'development': outcome['scores'][cid],
                      'matched_development_gain': pilot.improvement(cid, outcome['scores'], prior, 'confirm'),
                      'development_dominators': dominators,
                      'origins': [arm for arm, ids in outcome['histories'].items() if cid in ids]}
        selected.add(cid)

    for pair in previous.REPS:
        scores = {cid: (r['Q'], r['T']) for cid, r in dev[pair]['scores'].items() if pilot.valid(r)}
        dominated_by = {cid: sum(q <= a and t <= b and (q < a or t < b) for q, t in scores.values())
                        for cid, (a, b) in scores.items()}
        for i, seat in enumerate(('quality', 'speed')):
            eligible = set(scores) - selected
            cid = min(eligible, key=lambda c: (dominated_by[c], scores[c][i], scores[c][1-i], c))
            add(cid, pair, seat, dominated_by[cid])
    for pair, prefix in ANCHORS.items():
        cid, = [c for c in historical_finalists if c.startswith(prefix)]
        add(cid, pair, 'prior_frontier')
    assert len(picks) == 8
    frozen = {'source_protocol_sha256': sha(previous.PLAN), 'development_sha256': sha(dev_path),
              'prior_finalists_sha256': sha(finals_path), 'controls': prior['controls'], 'picks': picks}
    if FROZEN.exists():
        assert read(FROZEN) == frozen
    else:
        write(FROZEN, frozen)
    return frozen


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    prior = read(previous.PLAN)
    base.timing.verify(prior)
    assert read(previous.OUT / 'state.json')['status'] == 'completed'
    frozen = pick_specs(prior)
    parts = base.timing.datasets(DATA, {'batch1': 1, 'batch2': 1, 'batch3': 1}, 9426127000)
    with np.load(DATA, allow_pickle=False) as bundle:
        fingerprints = {k: base.fingerprint(bundle[k]) for k in bundle.files}
    fresh = set(fingerprints.values())
    assert len(fresh) == len(fingerprints) == 12
    history = {Path(p).resolve() for p in prior['deduplicated_against']}
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as bundle:
            for name in bundle.files:
                try:
                    points = bundle[name]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(z) in fresh for z in points.reshape(-1, 400, 2)), path
    rng = random.Random(2056120701)
    cases = []
    for part in parts.values():
        assert Counter(c['dist'] for c in part) == dict.fromkeys(base.DIST, 1)
        rng.shuffle(part)
        for case in part:
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = fingerprints[case['id']]
            case['solver_seeds'] = [2056120800 + 2*len(cases) + j for j in range(2)]
            cases.append(case)
    locked = [Path(__file__), DESIGN, DATA, FROZEN, previous.PLAN,
              previous.OUT / 'development_summary.json', previous.OUT / 'frozen_finalists.json']
    configs = {**prior['configs'], **{k: v['spec'] for k, v in frozen['picks'].items()}}
    plan = {**prior, 'files': {**prior['files'], **{str(p): sha(p) for p in locked}},
            'maps': {'retest': cases}, 'configs': configs, 'retest_ids': list(frozen['picks']),
            'bootstrap_seed': 2056120812, 'bootstrap_draws': 20000,
            'deduplicated_against': list(map(str, sorted(history))), 'api_calls': 0}
    write(PLAN, plan)
    return plan


def retest(folder, meter, plan):
    cases = plan['maps']['retest']
    controls = list(plan['controls'].values())
    ids = [*controls, *plan['retest_ids']]
    tested = meter.evaluate(folder, cases, ids, plan['configs'], 0)
    rows = pilot.metric_rows(tested, {c['id']: c for c in cases})
    assert len(rows) == 288 == len(list((folder / 'raw').glob('*.json')))
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    scores = pilot.metrics(rows, ids)
    assert all(pilot.valid(scores[c]) for c in controls)
    groups = defaultdict(list)
    for row in rows:
        groups[row['candidate'], row['map']].append(row)
    assert all(len(v) == 2 for v in groups.values())
    values = {cid: {key: np.array([np.mean([r[key] for r in groups[cid, c['id']]]) for c in cases])
                    for key in ('Q', 'T', 'F', 'H')} for cid in ids if pilot.valid(scores[cid])}
    draws = base.bootstrap(cases, plan)
    results = {}
    for cid in plan['retest_ids']:
        point = pilot.improvement(cid, scores, plan, 'confirm')
        if point is None:
            results[cid] = {'failure': True, 'passed': False}
            continue
        x = values[cid]
        against = {c: {'quality_gain_pp': runner.stats(values[c]['Q']-x['Q'], draws),
                       'time_ratio': runner.stats(x['T'], draws, values[c]['T'])}
                   for c in controls}
        q = point['q_pass'] and all(v['quality_gain_pp']['ci95'][0] > 0 for v in against.values())
        t = point['s_pass'] and all(v['time_ratio']['ci95'][1] < 1 for v in against.values())
        results[cid] = {'point': point, 'against_controls': against, 'quality_confirmed': q,
                        'speed_confirmed': t, 'passed': q or t}
    return {'measurements': len(rows), 'scores': scores, 'comparisons': results,
            'quality_ref': min(controls, key=lambda c: (scores[c]['Q'], c)),
            'speed_ref': min(controls, key=lambda c: (scores[c]['T'], c))}


def report(result):
    frozen = read(FROZEN)
    lines = ['# 未入选候选独立补测', '',
             '六个原未入选候选、两个既往前沿贡献候选和四个固定参照同场测量。12 张新图，每图两个种子，全程零 API。',
             '', '| 候选 | 席位 | 原开发质量改善 | 新图质量改善 | 原开发时间节省 | 新图时间节省 | 通过 |',
             '| --- | --- | ---: | ---: | ---: | ---: | --- |']
    for cid, pick in frozen['picks'].items():
        cmp = result['comparisons'][cid]
        old = pick['matched_development_gain']
        new = cmp.get('point')
        both = f"{old['quality_gain_pp']:+.4f} | {new['quality_gain_pp']:+.4f} | {old['speed_saving']:+.2%} | {new['speed_saving']:+.2%}" if new else '— | — | — | —'
        lines.append(f"| {cid[:10]} | {pick['pair']} {pick['seat']} | {both} | {'通过' if cmp['passed'] else '未通过'} |")
    missed = [c[:10] for c,v in frozen['picks'].items() if v['seat']!='prior_frontier' and result['comparisons'][c]['passed']]
    lines.extend(['', '质量改善以百分点计，正值表示收益；开发与新图各使用同场最佳固定参照。',
                  f'六个原未入选候选中通过 {len(missed)} 个。' + ('名单为 ' + '、'.join(missed) + '。' if missed else ''),
                  '完整配对区间和计分数据见 summary.json 与 retest/attempt_core06/per_seed.csv。', ''])
    (OUT / '结论.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            state = OUT / 'state.json'
            if state.exists() and read(state)['status'] == 'completed':
                print('Independent retest already completed.', flush=True)
                return
            search.OUT, search.PLAN = OUT, PLAN
            segmented.POLICY = PLAN
            segmented.pinned.set_process_core(last.CORE)
            refine.screen.previous.set_highqos()
            print(f'Independent retest frozen. Power: {segmented.power_status()}', flush=True)
            write(state, {'status': 'running', 'stage': 'retest', 'candidates': 12, 'api_calls': 0})
            try:
                begin = time.perf_counter()
                engine = base.previous.engine
                engine.source = lambda cid: Path(plan['references'][cid])
                solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
                torch.set_num_threads(plan['torch_threads'])
                models = {cid: engine.model(cid) for cid in plan['references']}
                calibrated = bind(last.calibrated, OUT=OUT, PLAN=PLAN)
                with np.load(DATA, allow_pickle=False) as dataset, np.load(search.calibration.previous.DATA, allow_pickle=False) as sentinel:
                    meter = refine.Measurements(dataset, plan, solve, aco, models)
                    result = calibrated('retest', lambda folder: retest(folder, meter, plan), sentinel, aco, plan)
                write(OUT / 'summary.json', {**result, 'protocol_sha256': sha(PLAN),
                                             'elapsed_seconds_this_session': time.perf_counter()-begin, 'api_calls': 0})
                report(result)
                write(state, {'status': 'completed', 'stage': 'retest', 'measurements': 288, 'api_calls': 0})
                print('Independent retest complete.', flush=True)
            except InterruptedError as exc:
                write(state, {**read(state), 'status': 'paused', 'reason': str(exc)})
                print(f'Paused: {exc}', flush=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
