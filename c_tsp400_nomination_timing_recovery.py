"""Qualify an execution core using only the already-frozen calibration workload."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_tsp400_nomination_prospective as study

p, np = study.p, study.np
ROOT = study.OUT/'timing_diagnostic'
RECOVERY = ROOT/'policy.json'
CORES = (10, 12, 8, 6)


def qualify():
    plan = study.prepare()
    p.search.OUT, p.search.PLAN = study.OUT, study.PLAN
    if RECOVERY.exists():
        recovery = p.read(RECOVERY)
        assert recovery['protocol_sha256'] == p.sha(study.PLAN)
        assert recovery['script_sha256'] == p.sha(__file__)
        assert all(p.sha(Path(path)) == digest and p.read(Path(path))['passed']
                   for path, digest in recovery['evidence'].items())
        return recovery
    ROOT.mkdir(exist_ok=True)
    p.screen.previous.set_highqos()
    _, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    benchmark = {**plan, 'controls': plan['timing_controls']}
    results = {}
    with np.load(p.search.calibration.previous.DATA, allow_pickle=False) as archive:
        for core in CORES:
            p.segmented.pinned.set_process_core(core)
            checks = []
            for trial in (1, 2):
                study.stop()
                folder = ROOT/f'core_{core}'/f'check_{trial}'
                folder.mkdir(parents=True, exist_ok=True)
                status = p.search.sentinel(folder, archive, aco, benchmark)
                measurements = [row['actual']['iterations_at']['2s'] for row in status['runs']]
                print(f'Core {core}, check {trial}: passed={status["passed"]}, rounds={measurements}', flush=True)
                checks.append({'passed': status['passed'], 'rounds_2s': measurements})
                if not status['passed']:
                    break
            results[core] = checks
            if len(checks) == 2 and all(check['passed'] for check in checks):
                receipt_paths = [ROOT/f'core_{core}'/f'check_{trial}'/'result.json' for trial in (1, 2)]
                receipt = {'core': core, 'protocol_sha256': p.sha(study.PLAN), 'script_sha256': p.sha(__file__),
                           'evidence': {str(path): p.sha(path) for path in receipt_paths}, 'api_calls': 0}
                p.write(RECOVERY, receipt)
                return receipt
    p.write(ROOT/'no_qualified_core.json', {'checks': results, 'protocol_sha256': p.sha(study.PLAN), 'api_calls': 0})
    return None


def main():
    policy = qualify()
    if policy is None:
        return
    if policy['core'] == p.CORE:
        run = study.run
    else:
        for path in study.OUT.glob('*/segments/*/accepted.json'):
            assert p.read(path)['row']['identity']['recovery_policy_sha256'] == p.sha(RECOVERY)
        original = study.Measurements

        class RecoveredMeasurements(original):
            def __init__(self, *args):
                p.segmented.POLICY = RECOVERY
                super().__init__(*args)

        study.Measurements = RecoveredMeasurements
        p.CORE = policy['core']
        run = study.run
    print(f'Qualified core {policy["core"]}; resuming the frozen experiment.', flush=True)
    p.bind(study.n.prior.prior.base.prior.quality.main, OUT=study.OUT, STATE=study.STATE,
           prepare=study.prepare, run=run)()


if __name__ == '__main__':
    main()
