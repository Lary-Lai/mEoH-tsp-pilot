"""Compare both relocation lengths on every reserved TSP800 refinement turn."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_quality_tsp800_refinement_allocation as prior

p, fused, base = prior.p, prior.fused, prior.base
OUT = prior.OUT.with_name('20261210_TSP800_预留时间单城两城择优')
PLAN, DATA, STATE = OUT/'protocol.json', prior.DATA, OUT/'state.json'
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source = p.read(prior.PLAN)
    p.base.timing.verify(source)
    result = p.read(prior.OUT/'summary.json')
    assert p.read(prior.STATE)['status'] == 'completed' and result['holdout'] is None
    assert result['protocol_sha256'] == p.sha(prior.PLAN)
    configs = {**source['configs'], 'reserved_quality': {**source['configs']['reserved_quality'],
                                                      'reserve_policy': 'compare_both_lengths'}}
    files = [Path(__file__), prior.PLAN, prior.OUT/'summary.json', prior.OUT/'frozen_decision.json']
    plan = {**source, 'files': {**source['files'], **{str(path): p.sha(path) for path in files}},
            'configs': configs, 'development_data': str(DATA),
            'allocation_rule': 'After 1.8 s, evaluate both a single-city move and a two-city move before the '
                               'next 2-opt scan. Use the shortest valid result available within the time cap.'}
    p.write(PLAN, plan)
    return plan


def trajectory(points, seed, spec, aco, reference, plan, fixed=None):
    if spec.get('reserve_policy') != 'compare_both_lengths' or fixed is not None:
        return prior.trajectory(points, seed, spec, aco, reference, plan, fixed=fixed)

    def polish(now, origin, matrix, nearest, routes, events, rules, buffer, relocate):
        counts = {'single_scans': 0, 'block2_scans': 0, 'single_chosen': 0, 'block2_chosen': 0}
        cap = rules['deadlines']['2s']

        def compare_moves(matrix, route, cost, epsilon):
            counts['single_scans'] += 1
            single = prior.relocate_city(matrix, route, cost, epsilon)
            double = None
            if now() < cap:
                counts['block2_scans'] += 1
                double = prior.blocks.relocate_block(matrix, route, cost, epsilon, 2)
            if now() >= cap:
                return None
            if double is not None and (single is None or double[0] < single[0]):
                counts['block2_chosen'] += 1
                return double
            if single is not None:
                counts['single_chosen'] += 1
            return single

        result = prior.reserved_polish(now, origin, matrix, nearest, routes, events, rules, buffer, relocate,
                                       reserve_at=spec['reserve_at'], move_city=compare_moves)
        if result:
            result['move_lengths'] = counts
        return result

    profile = SimpleNamespace(prior=SimpleNamespace(polish=polish, relocate_city=prior.relocate_city),
                              relocate_block=prior.blocks.relocate_block)
    return p.bind(base.trajectory, prior=profile)(points, seed, spec, aco, reference, plan)


class Measurements(fused.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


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
    evaluate = p.bind(prior.evaluate, OUT=OUT, STATE=STATE)
    verify = p.bind(prior.acceptance, OUT=OUT, PLAN=PLAN, stop=stop, trajectory=trajectory)
    ids = prior.SCREEN
    with p.np.load(DATA, allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        verify(meter, plan)
        routine = OUT/'screen'/'summary.json'
        if routine.exists():
            screen = p.read(routine)
        else:
            screen = prior.assess(*evaluate('screen', 'screen', meter, plan, ids), ids, plan)
            p.write(routine, screen)
        passed = screen['comparisons']['reserved_quality']['passed']
        freeze = {'protocol_sha256': p.sha(PLAN), 'screen_sha256': p.sha(routine),
                  'qualified': passed, 'config': plan['configs']['reserved_quality'] if passed else None}
        lock = OUT/'frozen_decision.json'
        if lock.exists():
            assert p.read(lock) == freeze
        else:
            p.write(lock, freeze)
        holdout = None
        if passed:
            holdout = prior.assess(*evaluate('holdout', 'holdout', meter, plan, ids), ids, plan, independent=True)
    p.write(OUT/'summary.json', {'protocol_sha256': p.sha(PLAN), 'screen': screen, 'frozen': freeze,
                                  'holdout': holdout, 'api_calls': 0})
    p.write(STATE, {'status': 'completed', 'stage': 'holdout' if passed else 'screen',
                    'qualified': passed, 'api_calls': 0})


if __name__ == '__main__':
    p.bind(prior.blocks.quality.main, OUT=OUT, STATE=STATE, prepare=prepare, run=run)()
