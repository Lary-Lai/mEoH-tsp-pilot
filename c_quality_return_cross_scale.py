"""Independently confirm the frozen two-mode solvers at 200 and 800 cities."""
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_quality_solver_return_modes as previous
import c_quality_front_end_speed_screen as evaluator
from run_stage3d import coords

p, fused = previous.p, previous.fused
OUT = previous.OUT.with_name('20261210_single_block2_跨规模独立复验')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
SCALES = (200, 800)
IDS = previous.IDS
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(previous.PLAN)
    p.base.timing.verify(source)
    source_summary = p.read(previous.OUT/'summary.json')
    assert p.read(previous.STATE)['status'] == 'completed'
    assert source_summary['protocol_sha256'] == p.sha(previous.PLAN)
    assert source_summary['one_solver_two_modes_supported']
    assert source['return_ids'] == list(IDS) and source['return_caps'] == {'fast': 1.25, 'quality': 2.}
    assert source['baseline_iterations'] == 40 and source['target_iterations'] == 60
    assert source['configs']['block2_quality']['block_sizes'] == [2]
    assert all(source['configs'][cid]['refine_at'] == 1.5 for cid in IDS)
    rng = random.Random(2416121001)
    maps, arrays, excluded = {}, {}, []
    for index, n in enumerate(SCALES):
        for part, phase in enumerate(['smoke', *(f'confirm{i}' for i in range(1, 7))]):
            label = f'n{n}_{phase}'
            group = []
            for j, dist in enumerate(p.base.DIST):
                cid = f'{label}_{dist}'
                seed = 12626121000 + 100000*index + 1000*part + 100*j
                for _ in range(128):
                    points = coords(n, dist, seed)
                    if p.np.isfinite(points).all() and len(p.np.unique(points, axis=0)) == n:
                        break
                    excluded.append({'scale': n, 'map': cid, 'coordinate_seed': seed})
                    seed += 1000000
                else:
                    raise ValueError(f'Unable to generate distinct finite city positions for {cid}')
                arrays[cid] = points
                group.append({'id': cid, 'scale': n, 'dist': dist, 'coordinate_seed': seed,
                              'coordinate_sha256': p.base.fingerprint(points),
                              'solver_seeds': [2416121200 + 1000*index + 100*part + 2*j + k for k in range(2)]})
            rng.shuffle(group)
            maps[label] = group
    fresh = {case['coordinate_sha256'] for group in maps.values() for case in group}
    assert len(fresh) == len(arrays) == 56
    pending = OUT/'cases_build.npz'
    history = {file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(history - {DATA.resolve(), pending.resolve()}):
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if (points.ndim >= 2 and points.shape[-1] == 2 and points.shape[-2] in SCALES
                        and points.dtype.kind in 'fiu'):
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, *points.shape[-2:])), file
    p.np.savez_compressed(pending, **arrays)
    pending.replace(DATA)
    locked = [Path(__file__), DATA, previous.PLAN, previous.OUT/'summary.json', Path(previous.__file__),
              Path(evaluator.__file__), Path(coords.__code__.co_filename).resolve()]
    plan = {**source, 'files': {**source['files'], **{str(path): p.sha(path) for path in locked}},
            'maps': maps, 'scales': list(SCALES), 'rejected_coordinate_seeds': excluded,
            'calibration_map_size': 400, 'bootstrap_seed': 2416121020,
            'size_transfer': 'Freeze both solvers and the absolute time budgets. On each matching-size map and seed, '
                             'normalize by B0@40 and set the common target with SO_05@60 at the frozen seed offset. '
                             'Do not pool results or retune upon opening confirmation maps.',
            'api_calls': 0}
    p.write(PLAN, plan)
    return plan


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=previous.trajectory, stopped=stop)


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
    evaluate = p.bind(evaluator.evaluate, OUT=OUT, STATE=STATE)
    results = {}
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        # Complete both scale checks before any independent measurement is opened.
        for n in SCALES:
            folder = OUT/f'n{n}_acceptance'
            folder.mkdir(exist_ok=True)
            verify = p.bind(previous.acceptance, OUT=folder, PLAN=PLAN, stop=stop)
            verify(meter, {**plan, 'maps': {'smoke': plan['maps'][f'n{n}_smoke']}})
        for n in SCALES:
            stage = f'n{n}_confirm'
            receipt = OUT/stage/'summary.json'
            if receipt.exists():
                result = p.read(receipt)
                assert result['protocol_sha256'] == p.sha(PLAN)
            else:
                rows, cases = evaluate(stage, meter, plan, list(IDS))
                assert len(cases) == 24 and len(rows) == 192 and all(c['scale'] == n for c in cases)
                result = previous.compare(rows, cases, plan)
                result.update({'scale': n, 'protocol_sha256': p.sha(PLAN), 'api_calls': 0})
                p.write(receipt, result)
            results[str(n)] = result
            print(f'TSP{n}: {result["measurements"]} independent actual returns accepted.', flush=True)
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'scales': results, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'confirmation', 'scales': list(SCALES), 'api_calls': 0,
                   'measurements': sum(result['measurements'] for result in results.values())})


if __name__ == '__main__':
    p.bind(previous.prior.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
