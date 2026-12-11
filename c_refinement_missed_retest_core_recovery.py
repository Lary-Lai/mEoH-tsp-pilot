"""Run the same frozen retest on a core that passes the original calibration."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import c_refinement_missed_finalist_retest as retest


def main():
    original = retest.OUT
    initial = retest.read(retest.PLAN)
    retest.base.timing.verify(initial)
    assert retest.read(original / 'state.json')['status'] == 'paused'
    assert not list((original / 'retest').rglob('accepted.json'))
    assert not list((original / 'retest').rglob('raw/*.json'))
    evidence = original / 'diagnostics' / 'core_recovery.json'
    observations = retest.read(evidence)
    original_digest = retest.sha(retest.PLAN)
    assert observations['source_protocol_sha256'] == original_digest
    selected = next(trial for trial in observations['checks'] if trial['passed'])
    checks = [Path(selected[key]) for key in ('first', 'second')]
    for check in checks:
        sent = retest.read(check)
        assert sent['passed'] and sent['protocol_sha256'] == original_digest
    core = selected['core']
    output = original.with_name(original.name + f'_核心{core:02}')
    output.mkdir(exist_ok=True)
    frozen = (original / 'frozen_retest.json')
    locks = [Path(__file__), retest.PLAN, retest.DATA, frozen, evidence, *checks]
    plan = {**initial, 'files': {**initial['files'], **{str(p): retest.sha(p) for p in locks}},
            'execution_affinity': {'windows_logical_processor': core, 'qos': 'HighQoS',
                                   'source_protocol_sha256': original_digest,
                                   'reason': 'Original core failed two baseline checks before candidate timing'}}
    dest = output / 'protocol.json'
    if dest.exists():
        assert retest.read(dest) == plan
    else:
        retest.write(dest, plan)
    retest.OUT, retest.PLAN, retest.FROZEN = output, dest, frozen
    retest.last.CORE = core
    retest.main()


if __name__ == '__main__':
    main()
