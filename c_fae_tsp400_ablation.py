"""Factorial speed screen for the frozen TSP400 fae candidate."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_block2_fae_independent_pair as previous

source, p, fused = previous.source, previous.p, previous.fused
OUT = previous.OUT.with_name('20261213_TSP400_fae提速拆分对照')
PLAN, DATA, STATE = (OUT / key for key in ('protocol.json', 'cases.npz', 'state.json'))
START = source.START
IDS = (START, 'ants16', 'near40', 'ants16_near40', 'fae28efe0a')
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    old = p.read(previous.PLAN)
    p.base.timing.verify(old)
    result_path = previous.OUT/'summary.json'
    result = p.read(result_path)
    assert p.read(previous.STATE)['status'] == 'completed'
    assert result['protocol_sha256'] == p.sha(previous.PLAN)
    anchor = old['configs'][START]
    candidate = old['configs'][result['challenger']]
    assert result['challenger'].startswith('fae28efe0a')
    assert p.pilot.identifier(candidate) == result['challenger']
    assert (anchor['construction_ants'], anchor['amount'], anchor['k']) == (12, 32, 9)
    assert candidate == {**anchor, 'construction_ants': 16, 'amount': 40, 'k': 8}
    configs = {**old['configs'], 'ants16': {**anchor, 'construction_ants': 16},
               'near40': {**anchor, 'amount': 40},
               'ants16_near40': {**candidate, 'k': 9}, 'fae28efe0a': candidate}
    sizes = {**{f'screen{i}': 1 for i in range(1, 4)}, **{f'holdout{i}': 1 for i in range(1, 7)}}
    maps = p.base.timing.datasets(DATA, sizes, 13526121300)
    with p.np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 36
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history - {DATA.resolve()}):
        with p.np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2496121301)
    for i, cases in enumerate(maps.values()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2496121500 + 100*i + 2*j + k for k in range(2)]
    locked = [Path(__file__), DATA, previous.PLAN, result_path]
    plan = {**old, 'files': {**old['files'], **{str(path): p.sha(path) for path in locked}},
            'maps': maps, 'configs': configs, 'scales': [400], 'ablation_ids': list(IDS),
            'selection': 'On the 12 development maps, freeze all variants with at least 10% saving '
                         'and both fast-mode guards. On independent maps also require a positive paired '
                         'speed interval and test the two-second quality retention rule separately.',
            'bootstrap_seed': 2496121302, 'api_calls': 0}
    p.write(PLAN, plan)
    return plan


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=source.trajectory, stopped=stop)


def evaluate(stage, meter, plan, ids):
    expanded = {f'{cid}_{mode}': {**plan['configs'][cid], 'return_mode': mode}
                for cid in ids for mode in source.MODES}
    rows, cases = [], []
    folder = OUT/stage
    batches = [(name, group) for name, group in plan['maps'].items() if name.startswith(stage)]
    for i, (name, batch) in enumerate(batches):
        p.write(STATE, {'status': 'running', 'stage': stage, 'completed_batches': i, 'api_calls': 0})
        records = meter.evaluate(folder, batch, list(expanded), expanded, 8*i)
        scored = p.pilot.metric_rows(records, {case['id']: case for case in batch})
        for row, raw in zip(scored, (item for cid in records for item in records[cid])):
            assert not row['failure'] and row['candidate'] == raw['identity']['candidate']
            result = raw['result']
            assert result['returned'] == result['snapshots']['2s']
            cid, mode = row['candidate'].rsplit('_', 1)
            trace, hit = result['trace'], result['hit_event']
            row.update(candidate=cid, mode=mode, return_seconds=result['seconds'],
                       hit_iteration=hit['iteration'] if hit else None, completed_rounds=len(trace),
                       seconds_per_round=(trace[-1]['seconds']-trace[0]['seconds'])/(len(trace)-1)
                       if len(trace) > 1 else None)
        assert len(scored) == len(batch)*len(ids)*4
        rows.extend(scored)
        cases.extend(batch)
        print(f'{name}: {len(scored)} accepted returns.', flush=True)
    p.runner.csv_atomic(folder/'per_seed.csv', rows)
    return rows, cases


def summarize(rows, cases, ids, plan, independent):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['candidate'], row['mode'], row['map']].append(row)
    assert len(grouped) == 2*len(ids)*len(cases)
    assert all(len({row['seed'] for row in group}) == 2 for group in grouped.values())
    values = {cid: {mode: {key: p.np.asarray([p.np.mean([r[key] for r in grouped[cid, mode, case['id']]])
                                            for case in cases]) for key in ('return_seconds', 'Q', 'H')}
                    for mode in source.MODES} for cid in ids}
    draws = p.base.bootstrap(cases, plan)
    gates = plan['pair_gates']

    def speed(a, b):
        ratio = p.runner.stats(values[a]['fast']['return_seconds'], draws, values[b]['fast']['return_seconds'])
        return {'estimate': 1-ratio['estimate'], 'ci95': [1-ratio['ci95'][1], 1-ratio['ci95'][0]]}

    results, diagnostics = {}, {}
    for cid in ids:
        fast_rows = [r for r in rows if r['candidate'] == cid and r['mode'] == 'fast']
        hits = [r['hit_iteration'] for r in fast_rows if r['hit_iteration'] is not None]
        periods = [r['seconds_per_round'] for r in fast_rows if r['seconds_per_round'] is not None]
        diagnostics[cid] = {'fast_seconds': float(values[cid]['fast']['return_seconds'].mean()),
                            'fast_hits': len(hits), 'mean_hit_round': float(p.np.mean(hits)) if hits else None,
                            'mean_seconds_between_rounds': float(p.np.mean(periods)) if periods else None}
        if cid == START:
            continue
        a, b = values[cid], values[START]
        saving = speed(cid, START)
        loss = p.runner.stats(a['fast']['Q']-b['fast']['Q'], draws)
        hit = p.runner.stats(100*(b['fast']['H']-a['fast']['H']), draws)
        long = p.runner.stats(a['quality']['Q']-b['quality']['Q'], draws)
        passed = (saving['estimate'] >= gates['speed_saving']
                  and loss['estimate'] <= gates['fast_quality_loss_pp']
                  and hit['estimate'] <= gates['fast_hit_loss_pp']
                  and (not independent or saving['ci95'][0] > 0))
        retained = long['ci95'][1] <= gates['two_second_loss_upper_pp']
        results[cid] = {'speed_saving': saving, 'fast_quality_loss_pp': loss, 'fast_hit_loss_pp': hit,
                        'two_second_quality_loss_pp': long, 'speed_passed': bool(passed),
                        'promotion_supported': bool(independent and passed and retained)}
    contrasts = {}
    if set(ids) == set(IDS):
        contrasts = {'ants_at_32': speed('ants16', START), 'ants_at_40': speed('ants16_near40', 'near40'),
                     'width_at_12': speed('near40', START), 'width_at_16': speed('ants16_near40', 'ants16'),
                     'k8_at_16_40': speed('fae28efe0a', 'ants16_near40')}
    return {'maps': len(cases), 'measurements': len(rows), 'comparisons': results,
            'fast_diagnostics': diagnostics, 'component_speed_contrasts': contrasts}


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        screen_path = OUT/'screen'/'summary.json'
        if screen_path.exists():
            screen = p.read(screen_path)
        else:
            screen = summarize(*evaluate('screen', meter, plan, IDS), IDS, plan, False)
            p.write(screen_path, screen)
        selected = [cid for cid in IDS[1:] if screen['comparisons'][cid]['speed_passed']]
        frozen = {'protocol_sha256': p.sha(PLAN), 'screen_sha256': p.sha(screen_path),
                  'nominees': selected, 'configs': {cid: plan['configs'][cid] for cid in selected}}
        path = OUT/'frozen_finalists.json'
        if path.exists():
            assert p.read(path) == frozen
        else:
            p.write(path, frozen)
        print(f'Screen complete: {len(selected)} finalists frozen.', flush=True)
        holdout = None
        if selected:
            ids = [START, *selected]
            holdout = summarize(*evaluate('holdout', meter, plan, ids), ids, plan, True)
    p.write(OUT/'summary.json', {'screen': screen, 'holdout': holdout, 'frozen': frozen, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout' if selected else 'screen',
                   'nominees': selected, 'api_calls': 0})


if __name__ == '__main__':
    p.bind(source.base.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
