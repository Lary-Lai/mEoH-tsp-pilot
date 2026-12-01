"""Replay the development evaluations with a shared terminal archive policy."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

from final_archive import Evaluation, freeze


def check_edge_cases():
    endpoints = [Evaluation('quality', 1, 4), Evaluation('speed', 4, 1)]
    rest = [Evaluation('middle', 2, 2), Evaluation('dominated', 5, 5), Evaluation('same', 4, 1)]
    assert freeze(endpoints + rest, 1)['selected'] == ['quality']
    result = freeze(endpoints + rest, 3)
    assert result['front'] == ['quality', 'middle', 'same', 'speed']
    assert result['selected'] == ['quality', 'same', 'middle']
    assert freeze(reversed(endpoints + rest), 3) == result
    assert freeze([Evaluation('best', 1, 1), *rest], 3)['selected'] == ['best']
    assert freeze([], 3)['selected'] == []
    try:
        freeze([Evaluation('x', 1, 2), Evaluation('x', 2, 1)])
    except ValueError:
        pass
    else:
        raise AssertionError('Conflicting history should be rejected')


def replay():
    check_edge_cases()
    run = HERE / 'runs' / 'pilot01'
    protocol = json.loads((run / 'protocol.json').read_text(encoding='utf-8'))
    for path, digest in protocol['files'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    selection = json.loads((run / 'frozen_selection.json').read_text(encoding='utf-8'))
    cases = protocol['instances']['development']
    records = [json.loads((run / 'raw' / f'{case["id"]}.json').read_text(encoding='utf-8')) for case in cases]
    ids = protocol['ids']
    assert all(row['valid'] and set(row['records']) == set(ids) for row in records)
    history = []
    for cid in ids:
        measured = [row['records'][cid] for row in records]
        pair = np.array([(r['gap']['5.09s'], r['seconds12']) for r in measured]).mean(0)
        np.testing.assert_allclose(pair, selection['development_objectives'][cid], rtol=0, atol=1e-12)
        history.append(Evaluation(cid, *map(float, pair)))

    capacity = protocol['capacity']
    shared = freeze(history, capacity)
    assert shared['quality_endpoint'] == 'grid_05'
    assert shared['speed_endpoint'] == 'SO_05'
    assert 'grid_05' not in selection['groups']['meoh']
    report = {'api_calls': 0, 'development_instances': len(cases), 'candidates_per_history': len(history),
              'capacity': capacity, 'old_working_pools': selection['groups'],
              'shared_history_archive': shared,
              'frozen_by_policy': {policy: freeze(history, capacity)['selected']
                                   for policy in selection['groups']},
              'historical_objectives_verified': True}
    dest = run / 'archive_replay.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(dest)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    replay()
