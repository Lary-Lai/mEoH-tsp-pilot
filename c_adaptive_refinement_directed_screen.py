"""Zero-API paired screening of earlier stagnation triggers on fresh TSP400 maps."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import msvcrt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import c_adaptive_refinement_trigger as prior

OUT = prior.OUT.with_name('20261207_自适应精修触发_零API定向筛选')
PLAN = OUT / 'protocol.json'
DATA = OUT / 'cases.npz'
VARIANTS = {
    'earlier_110': {'check_from': 1.1},
    'shorter_quiet4': {'quiet_iterations': 4},
    'earlier_110_quiet4': {'check_from': 1.1, 'quiet_iterations': 4},
}


def prepare():
    if PLAN.exists():
        return prior.bind(prior.prepare, PLAN=PLAN)()
    def datasets(path, sizes, seed):
        return prior.base.timing.datasets(path, sizes, seed + 250000)
    def freeze(path, plan):
        controls = {**plan['controls'], 'prior_adaptive': prior.ADAPTIVE}
        plan.update(controls=controls, screen_controls=controls, modes=list(VARIANTS))
        plan['configs'].update({
            cid: {**plan['configs'][prior.ADAPTIVE], 'trigger_overrides': overrides}
            for cid, overrides in VARIANTS.items()
        })
        plan['files'].update({str(p): prior.sha(p) for p in
                              (Path(__file__), prior.PLAN, prior.OUT / 'summary.json')})
        for cases in plan['maps'].values():
            for case in cases:
                case['coordinate_seed'] += 250000
                case['solver_seeds'] = [seed + 30000 for seed in case['solver_seeds']]
        prior.write(path, plan)
    class DatasetProxy:
        timing = SimpleNamespace(datasets=datasets, verify=prior.base.timing.verify)
        fingerprint = staticmethod(prior.base.fingerprint)
        DIST = prior.base.DIST
    return prior.bind(prior.prepare, OUT=OUT, PLAN=PLAN, DATA=DATA, base=DatasetProxy(), write=freeze)()


def stop():
    prior.bind(prior.stop, OUT=OUT)()


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    overrides = spec.get('trigger_overrides')
    if overrides:
        plan = {**plan, 'trigger_rules': {**plan['trigger_rules'], **overrides}}
    return prior.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)


class Measurements(prior.Measurements):
    timed_block = prior.bind(prior.pilot.Measurements.block, trajectory=trajectory, stopped=stop)


def run(plan):
    state = OUT / 'state.json'
    if state.exists() and prior.read(state)['status'] == 'completed':
        return
    prior.base.previous.engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = prior.base.previous.search.old.roco.old.fd.fc.setup()
    prior.torch.set_num_threads(plan['torch_threads'])
    models = {cid: prior.base.previous.engine.model(cid) for cid in plan['references']}
    try:
        prior.write(state, {'status': 'running', 'stage': 'acceptance', 'api_calls': 0})
        with prior.np.load(DATA, allow_pickle=False) as archive:
            prior.bind(prior.smoke, OUT=OUT, PLAN=PLAN, stop=stop)(archive, aco, plan)
            acceptance = OUT / 'variants_acceptance.json'
            if not acceptance.exists():
                checks = {}
                for cid in VARIANTS:
                    spec = plan['configs'][cid]
                    rules = {**plan['trigger_rules'], **spec['trigger_overrides']}
                    test_plan = {**plan, 'trigger_rules': rules}
                    checks[cid] = []
                    for case in plan['maps']['smoke']:
                        stop()
                        row = trajectory(archive[case['id']], case['solver_seeds'][0], spec, aco,
                                         {'baseline': 1., 'target': 0.}, plan)
                        assert row['refinement'] and not row['algorithm_error']
                        events = prior.verify_phase(row, test_plan, 'adaptive')
                        checks[cid].append({'map': case['id'], 'reason': row['refinement']['reason'],
                                            'start': row['refinement']['started'], 'published': len(events)})
                    assert sum(row['published'] for row in checks[cid]) > 0
                prior.write(acceptance, {'protocol_sha256': prior.sha(PLAN), 'checks': checks})
            else:
                assert prior.read(acceptance)['protocol_sha256'] == prior.sha(PLAN)
            meter = Measurements(archive, plan, solve, aco, models)
            ids = [*plan['controls'].values(), *plan['modes']]
            records, cases = {cid: [] for cid in ids}, []
            for i, stage in enumerate(plan['batches']):
                prior.write(state, {'status': 'running', 'stage': 'screen', 'completed_batches': i, 'api_calls': 0})
                group = plan['maps'][stage]
                rows = meter.evaluate(OUT / 'screen', group, ids, plan['configs'], 8*i)
                for cid in ids:
                    records[cid].extend(rows[cid])
                cases.extend(group)
                print(f'{stage}: accepted {sum(map(len, rows.values()))} timings.', flush=True)
            result = prior.bind(prior.screen.summarize, OUT=OUT, PLAN=PLAN)(records, cases, plan)
            result['triggers'] = {}
            for cid in (prior.FIXED, prior.ADAPTIVE, *VARIANTS):
                spec = plan['configs'][cid]
                rules = {**plan['trigger_rules'], **spec.get('trigger_overrides', {})}
                phases, hits = [], Counter()
                for item in records[cid]:
                    row = item['result']
                    prior.verify_phase(row, {**plan, 'trigger_rules': rules}, spec['trigger_mode'])
                    phase, hit = row['refinement'], row['hit_event']
                    if hit is None:
                        hits['missed'] += 1
                    elif phase is None or hit['seconds'] <= phase['started']:
                        hits['before'] += 1
                    else:
                        hits['during' if hit['source'] == 'refine' else 'after'] += 1
                    if phase:
                        phases.append(phase)
                result['triggers'][cid] = {'hit_timing': dict(hits),
                                           'reasons': dict(Counter(p['reason'] for p in phases)),
                                           'mean_start': sum(p['started'] for p in phases)/len(phases) if phases else None}
        prior.write(OUT / 'summary.json', result)
        prior.write(state, {'status': 'completed', 'stage': 'screen', 'completed_batches': 4,
                            'measurements': result['measurements'], 'qualified': result['qualified'], 'api_calls': 0})
    except InterruptedError as exc:
        prior.write(state, {**prior.read(state), 'status': 'paused', 'reason': str(exc)})
        print(f'Paused: {exc}', flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            plan = prepare()
            prior.search.OUT, prior.search.PLAN = OUT, PLAN
            prior.segmented.POLICY = PLAN
            prior.segmented.pinned.set_process_core(prior.CORE)
            prior.screen.previous.set_highqos()
            print(f'Frozen directed-screen protocol. Power: {prior.segmented.power_status()}', flush=True)
            run(plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()