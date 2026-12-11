"""Screen changes to fast construction while preserving the frozen late refinement."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_quality_solver_return_modes as prior

p, fused = prior.p, prior.fused
OUT = prior.OUT.with_name('20261210_前段提速_实际停止规则零API筛选')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
REF = 'block2'
MODES = ('fast', 'quality')
VARIANTS = {
    'near24': {'amount': 24},
    'near40': {'amount': 40},
    'ants8': {'construction_ants': 8},
    'ants16': {'construction_ants': 16},
    'repair1': {'repair_steps': 1},
    'repair128': {'pairs_per_repair': 128},
}
stop = p.bind(p.stop, OUT=OUT)


def ids_for(candidates):
    return [f'{cid}_{mode}' for cid in candidates for mode in MODES]


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(prior.PLAN)
    p.base.timing.verify(source)
    previous = p.read(prior.OUT/'summary.json')
    assert p.read(prior.STATE)['status'] == 'completed'
    assert previous['protocol_sha256'] == p.sha(prior.PLAN) and previous['one_solver_two_modes_supported']
    base_configs = source['configs']
    assert source['ants'] == 12 and source['return_caps'] == {'fast': 1.25, 'quality': 2.}
    assert base_configs['block2_fast']['amount'] == 32
    assert base_configs['block2_fast']['repair_steps'] == 2
    assert base_configs['block2_fast']['pairs_per_repair'] == 256
    assert all(base_configs[f'block2_{mode}']['block_sizes'] == [2] and
               base_configs[f'block2_{mode}']['refine_at'] == 1.5 for mode in MODES)
    configs = {**base_configs, **{f'{cid}_{mode}': {**base_configs[f'{REF}_{mode}'], **changes}
                                for cid, changes in VARIANTS.items() for mode in MODES}}
    sizes = {'smoke': 1, **{f'screen{i}': 1 for i in range(1, 4)},
             **{f'holdout{i}': 1 for i in range(1, 7)}}
    maps = p.base.timing.datasets(DATA, sizes, 12426121000)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 40
    history = {file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(history - {DATA.resolve()}):
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), file
    rng = random.Random(2396121001)
    for i, cases in enumerate(maps.values()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2396121200 + 100*i + 2*j + k for k in range(2)]
    locked = [Path(__file__), DATA, prior.PLAN, prior.OUT/'summary.json', Path(prior.__file__)]
    plan = {**source, 'files': {**source['files'], **{str(file): p.sha(file) for file in locked}},
            'maps': maps, 'configs': configs, 'front_end_variants': VARIANTS, 'speed_reference': REF,
            'front_end_gates': {'minimum_time_saving': .10, 'max_hit_loss': .05, 'max_fast_q_loss_pp': .25,
                                'quality_retention_margin_pp': .10, 'min_split_q_loss_pp': .25,
                                'max_nominees': 2},
            'selection': 'Nominate up to two speed-qualified variants, preferring those retaining two-second quality. '
                         'Among variants in the same category, rank by actual faster return, then by two-second quality.',
            'holdout_rule': 'Same speed threshold. Paired 95% bounds must also support faster returns and the fast '
                            'quality and hit guards. A gain can be confirmed with a two-second quality tradeoff.',
            'bootstrap_seed': 2396121020, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


def trajectory(points, seed, spec, aco, reference, plan, fixed=None):
    if 'construction_ants' in spec:
        plan = {**plan, 'ants': spec['construction_ants']}
    return prior.trajectory(points, seed, spec, aco, reference, plan, fixed=fixed)


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def acceptance(meter, plan):
    path = OUT/'acceptance.json'
    if path.exists():
        assert p.read(path)['protocol_sha256'] == p.sha(PLAN)
        return
    case = plan['maps']['smoke'][0]
    points, seed = meter.archive[case['id']], case['solver_seeds'][0]
    configs = plan['configs']
    reference = {'baseline': 1., 'target': 1e6}
    checks = {}
    for cid in [REF, *VARIANTS]:
        stop()
        fast_spec, quality_spec = (configs[name] for name in ids_for([cid]))
        assert fast_spec['block_sizes'] == quality_spec['block_sizes'] == [2]
        assert fast_spec['refine_at'] == quality_spec['refine_at'] == 1.5
        fixed_fast = trajectory(points, seed, fast_spec, meter.aco, reference, plan, fixed=8)
        fixed_quality = trajectory(points, seed, quality_spec, meter.aco, reference, plan, fixed=8)
        signature = lambda run: [(r['objective'], r['route_key'], r['pheromone_sha256']) for r in run['trace']]
        assert not fixed_fast['algorithm_error'] and not fixed_quality['algorithm_error']
        assert len(fixed_fast['trace']) == 8 and signature(fixed_fast) == signature(fixed_quality)
        assert fixed_fast['routes'] == fixed_quality['routes']
        actual = trajectory(points, seed, fast_spec, meter.aco, reference, plan)
        assert actual['stop_reason'] == 'target' and len(actual['trace']) == 1 and actual['returned'] == actual['hit_event']
        checks[cid] = {'stop_seconds': actual['seconds'], 'same_construction_across_modes': True}
    p.write(path, {'protocol_sha256': p.sha(PLAN), 'checks': checks})
    print('Acceptance passed: paired construction and immediate actual returns.', flush=True)


def evaluate(stage, meter, plan, ids):
    rows, cases = [], []
    for i, (key, batch) in enumerate((k, v) for k, v in plan['maps'].items() if k.startswith(stage)):
        p.write(STATE, {'status': 'running', 'stage': stage, 'completed_batches': i, 'api_calls': 0})
        records = meter.evaluate(OUT/stage, batch, ids, plan['configs'], i*3)
        entries = p.pilot.metric_rows(records, {c['id']: c for c in batch})
        for row, raw in zip(entries, (item for cid in records for item in records[cid])):
            result = raw['result']
            assert row['candidate'] == raw['identity']['candidate']
            assert result['returned'] == result['snapshots']['2s']
            row.update(return_seconds=result['seconds'], stop_reason=result['stop_reason'],
                       deadline_overrun=result['deadline_overrun'])
        rows.extend(entries)
        cases.extend(batch)
        print(f'{key}: {len(entries)} actual returns accepted.', flush=True)
    p.runner.csv_atomic(OUT/stage/'per_seed.csv', rows)
    return rows, cases


def assess(rows, cases, candidates, plan, independent):
    ids = ids_for(candidates)
    groups = defaultdict(list)
    for row in rows:
        groups[row['candidate'], row['map']].append(row)
    assert len(groups) == len(ids)*len(cases) and all(len(group) == 2 for group in groups.values())
    valid = {cid for cid in ids if all(not row['failure'] for case in cases for row in groups[cid, case['id']])}
    values = {cid: {key: p.np.asarray([p.np.mean([row[key] for row in groups[cid, case['id']]])
                                      for case in cases]) for key in ('Q', 'H', 'return_seconds')}
              for cid in valid}
    base_fast, base_quality = (values[cid] for cid in ids_for([REF]))
    draws = p.base.bootstrap(cases, plan)
    stats = p.runner.stats
    gates = plan['front_end_gates']
    comparisons = {}
    for cid in candidates[1:]:
        quick, long = ids_for([cid])
        if quick not in values or long not in values:
            comparisons[cid] = {'speed_pass': False, 'invalid': True}
            continue
        fast, quality = values[quick], values[long]
        time_ratio = stats(fast['return_seconds'], draws, base_fast['return_seconds'])
        q_fast = stats(fast['Q']-base_fast['Q'], draws)
        h_fast = stats(base_fast['H']-fast['H'], draws)
        q_long = stats(quality['Q']-base_quality['Q'], draws)
        h_long = stats(base_quality['H']-quality['H'], draws)
        speed_pass = (time_ratio['estimate'] <= 1-gates['minimum_time_saving']
                      and q_fast['estimate'] <= gates['max_fast_q_loss_pp']
                      and h_fast['estimate'] <= gates['max_hit_loss'])
        quality_retained = q_long['estimate'] <= gates['quality_retention_margin_pp'] and h_long['estimate'] <= gates['max_hit_loss']
        if independent:
            speed_pass = (speed_pass and time_ratio['ci95'][1] < 1
                          and q_fast['ci95'][1] <= gates['max_fast_q_loss_pp']
                          and h_fast['ci95'][1] <= gates['max_hit_loss'])
            quality_retained = (quality_retained and q_long['ci95'][1] <= gates['quality_retention_margin_pp']
                                and h_long['ci95'][1] <= gates['max_hit_loss'])
        separate_roles = (independent and speed_pass and q_long['estimate'] >= gates['min_split_q_loss_pp']
                          and q_long['ci95'][0] > 0)
        comparisons[cid] = {'speed_pass': bool(speed_pass), 'time_ratio': time_ratio, 'fast_quality_loss_pp': q_fast,
                            'fast_hit_loss': h_fast, 'two_second_quality_loss_pp': q_long,
                            'two_second_hit_loss': h_long, 'two_second_quality_retained': bool(quality_retained),
                            'separate_roles_supported': bool(separate_roles)}
    means = {cid: {key: float(data.mean()) for key, data in value.items()} for cid, value in values.items()}
    return {'measurements': len(rows), 'maps': len(cases), 'means': means, 'comparisons': comparisons}


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        acceptance(meter, plan)
        screen_path = OUT/'screen_summary.json'
        candidates = [REF, *VARIANTS]
        if screen_path.exists():
            screen = p.read(screen_path)
        else:
            screen = assess(*evaluate('screen', meter, plan, ids_for(candidates)), candidates, plan, False)
            p.write(screen_path, screen)
        tests = screen['comparisons']
        qualified = [cid for cid in VARIANTS if tests[cid]['speed_pass']]
        qualified.sort(key=lambda cid: (not tests[cid]['two_second_quality_retained'],
                                        tests[cid]['time_ratio']['estimate'],
                                        tests[cid]['two_second_quality_loss_pp']['estimate'], cid))
        nominees = qualified[:plan['front_end_gates']['max_nominees']]
        freeze = {'protocol_sha256': p.sha(PLAN), 'screen_sha256': p.sha(screen_path),
                  'qualified': qualified, 'nominated': nominees, 'api_calls': 0}
        path = OUT/'frozen_finalists.json'
        if path.exists():
            assert p.read(path) == freeze
        else:
            p.write(path, freeze)
        print(f'Screen closed: {len(qualified)} qualified, {len(nominees)} frozen.', flush=True)
        holdout = None
        if nominees:
            contenders = [REF, *nominees]
            holdout = assess(*evaluate('holdout', meter, plan, ids_for(contenders)), contenders, plan, True)
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'screen': screen, 'holdout': holdout,
                                   'frozen': freeze, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout' if nominees else 'screen',
                   'nominated': nominees, 'api_calls': 0})


if __name__ == '__main__':
    p.bind(prior.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
