"""Recheck the frozen fae nominee against single_block2 with actual return rules."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_block2_two_scale_eoh as source

p, fused = source.p, source.fused
OUT = source.ROOT.with_name('20261211_single_block2与fae28efe0a_独立配对计时')
PLAN, DATA, STATE = (OUT / filename for filename in ('protocol.json', 'cases.npz', 'state.json'))
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    origin = source.ROOT/'online'
    protocol, freeze, report = (origin / filename for filename in
                                ('protocol.json', 'frozen_finalists.json', 'summary.json'))
    old, frozen, summary = (p.read(path) for path in (protocol, freeze, report))
    p.base.timing.verify(old)
    assert p.read(origin/'state.json')['status'] == 'completed'
    assert summary['protocol_sha256'] == frozen['protocol_sha256'] == p.sha(protocol)
    assert summary['frozen_sha256'] == p.sha(freeze)
    candidate = frozen['groups']['pair1']['PARETO']['speed']
    assert candidate.startswith('fae28efe0a') and p.pilot.identifier(frozen['configs'][candidate]) == candidate
    configs = {source.START: old['configs'][source.START], candidate: frozen['configs'][candidate]}
    assert old['return_caps'] == {'fast': 1.25, 'quality': 2.}
    rng = random.Random(2476121101)
    maps, arrays, rejected = {}, {}, []
    for part in range(6):
        group = []
        for index, size in enumerate(source.SCALES):
            for d, dist in enumerate(p.base.DIST):
                cid = f'confirm{part+1}_{size}_{dist}'
                seed = 13326121100 + 10000*part + 1000*index + 100*d
                for _ in range(128):
                    points = source.cross.coords(size, dist, seed)
                    if p.np.isfinite(points).all() and len(p.np.unique(points, axis=0)) == size:
                        break
                    rejected.append(seed)
                    seed += 1000000
                else:
                    raise ValueError(f'Unable to generate distinct city positions for {cid}')
                arrays[cid] = points
                solver = 2476121200 + 100*part + 16*index + 2*d
                group.append({'id': cid, 'dist': dist, 'scale': size, 'coordinate_seed': seed,
                              'coordinate_sha256': p.base.fingerprint(points), 'solver_seeds': [solver, solver+1]})
        rng.shuffle(group)
        maps[f'confirm{part+1}'] = group
    fresh = {case['coordinate_sha256'] for group in maps.values() for case in group}
    assert len(fresh) == len(arrays) == 48
    scratch = OUT/'cases_build.npz'
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history - {DATA.resolve(), scratch.resolve()}):
        with p.np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if (points.ndim >= 2 and points.shape[-1] == 2 and points.shape[-2] in source.SCALES
                        and points.dtype.kind in 'fiu'):
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, *points.shape[-2:])), path
    p.np.savez_compressed(scratch, **arrays)
    scratch.replace(DATA)
    locked = [Path(__file__), DATA, protocol, freeze, report, Path(source.__file__)]
    plan = {**old, 'files': {**old['files'], **{str(path): p.sha(path) for path in locked}},
            'maps': maps, 'configs': {**old['configs'], **configs},
            'pair_ids': list(configs), 'rejected_coordinate_seeds': rejected,
            'pair_gates': {'speed_saving': .10, 'fast_hit_loss_pp': 5., 'fast_quality_loss_pp': .25,
                           'two_second_loss_upper_pp': .10},
            'stopping_rule': 'Use each frozen solver with its existing 1.25 s fast and 2 s quality mode.',
            'comparison_rule': 'Equal mean of per-scale speed savings. Paired map bootstrap stratifies within '
                               'distributions and independently resamples sizes. Hit and fast gap guards are '
                               'applied to paired point estimates per scale. Two-second loss uses the upper CI '
                               'bound per scale to decide whether to promote the common reference.',
            'bootstrap_seed': 2476121102, 'bootstrap_draws': 20000, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=source.trajectory, stopped=stop)


def summarize(rows, cases, plan):
    anchor, challenger = plan['pair_ids']
    assert len(rows) == 384 and len(cases) == 48
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['candidate'], row['mode'], row['map']].append(row)
    assert len(grouped) == 192 and all(len({row['seed'] for row in group}) == 2 for group in grouped.values())
    assert all(not row['failure'] for row in rows)
    gates = plan['pair_gates']
    scales, bootstrap_speed = {}, []
    for index, n in enumerate(source.SCALES):
        subset = [case for case in cases if case['scale'] == n]
        assert Counter(case['dist'] for case in subset) == dict.fromkeys(p.base.DIST, 6)
        draws = p.base.bootstrap(subset, {**plan, 'bootstrap_seed': plan['bootstrap_seed']+index})
        values = {(cid, mode): {key: p.np.asarray([
            p.np.mean([row[key] for row in grouped[cid, mode, case['id']]]) for case in subset])
            for key in ('return_seconds', 'H', 'Q')} for cid in (anchor, challenger) for mode in source.MODES}
        baseline, new = (values[cid, 'fast'] for cid in (anchor, challenger))
        time_stats = p.runner.stats(new['return_seconds'], draws, baseline['return_seconds'])
        fast_loss = p.runner.stats(new['Q']-baseline['Q'], draws)
        hit_loss = p.runner.stats(100*(baseline['H']-new['H']), draws)
        long_loss = p.runner.stats(values[challenger, 'quality']['Q']-values[anchor, 'quality']['Q'], draws)
        speed = 1-new['return_seconds'][draws].mean(axis=1)/baseline['return_seconds'][draws].mean(axis=1)
        bootstrap_speed.append(speed)
        scales[str(n)] = {'maps': len(subset), 'paired_trials_per_configuration': len(subset)*2,
                          'speed_saving': 1-time_stats['estimate'],
                          'speed_saving_ci95': [1-time_stats['ci95'][1], 1-time_stats['ci95'][0]],
                          'fast_return_seconds': {cid: float(values[cid, 'fast']['return_seconds'].mean())
                                                  for cid in (anchor, challenger)},
                          'fast_hits': {cid: int(round(values[cid, 'fast']['H'].sum()*2))
                                        for cid in (anchor, challenger)},
                          'two_second_hits': {cid: int(round(values[cid, 'quality']['H'].sum()*2))
                                              for cid in (anchor, challenger)},
                          'fast_quality_loss_pp': fast_loss, 'fast_hit_loss_pp': hit_loss,
                          'two_second_quality_loss_pp': long_loss,
                          'fast_guard_passed': bool(fast_loss['estimate'] <= gates['fast_quality_loss_pp']
                                                   and hit_loss['estimate'] <= gates['fast_hit_loss_pp']),
                          'two_second_quality_retained': bool(long_loss['ci95'][1] <= gates['two_second_loss_upper_pp'])}
    saving = float(p.np.mean([result['speed_saving'] for result in scales.values()]))
    interval = p.np.quantile(p.np.mean(bootstrap_speed, axis=0), [.025, .975]).tolist()
    speed_pass = saving >= gates['speed_saving'] and interval[0] > 0 and all(
        value['fast_guard_passed'] for value in scales.values())
    quality_pass = all(value['two_second_quality_retained'] for value in scales.values())
    return {'maps': len(cases), 'measurements': len(rows), 'reference': anchor, 'challenger': challenger,
            'by_scale': scales, 'equal_weight_speed_saving': {'estimate': saving, 'ci95': interval},
            'speed_confirmed': bool(speed_pass), 'two_second_quality_retained': bool(quality_pass),
            'promotion_supported': bool(speed_pass and quality_pass), 'api_calls': 0}


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    while p.segmented.power_status()['ac_line'] != 1:
        p.search.stop()
        p.write(STATE, {'status': 'waiting_for_ac', 'stage': 'power', 'api_calls': 0})
        time.sleep(15)
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    rows, cases = [], []
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        meter.origins = {}
        for i, (name, batch) in enumerate(plan['maps'].items()):
            p.write(STATE, {'status': 'running', 'stage': 'confirmation', 'completed_batches': i, 'api_calls': 0})
            entries, _ = source.measure(meter, OUT/'confirmation', batch, plan['pair_ids'], plan['configs'], 3*i)
            assert len(entries) == 64
            rows.extend(entries)
            cases.extend(batch)
            print(f'{name}: {len(entries)} accepted paired returns.', flush=True)
    p.runner.csv_atomic(OUT/'per_seed.csv', rows)
    result = summarize(rows, cases, plan)
    p.write(OUT/'summary.json', {**result, 'protocol_sha256': p.sha(PLAN)})
    p.write(STATE, {'status': 'completed', 'stage': 'confirmation', 'completed_batches': 6,
                   'measurements': len(rows), 'api_calls': 0, 'promotion_supported': result['promotion_supported']})


if __name__ == '__main__':
    p.bind(source.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
