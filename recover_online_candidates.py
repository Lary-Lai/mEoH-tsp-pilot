"""Recover candidate configurations rejected because of the JSON-mode marker."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import online_search as search
from candidate_response import parse_candidate

ORIGINAL = search.OUT
RECOVERY = HERE / 'runs' / 'online01_schema_recovery'


def recover():
    original_protocol = search.read(ORIGINAL / 'protocol.json')
    search.timing.verify(original_protocol)
    search.engine.source = search.source
    responses = sorted((ORIGINAL / 'responses').glob('*.json'))
    assert len(responses) == sum(search.read(ORIGINAL / 'reports/search_summary.json')['ledger'][arm]['calls']
                                 for arm in search.ARMS)

    initial = {json.dumps(search.engine.parameters(cid), sort_keys=True) for cid in search.INITIAL}
    accepted = defaultdict(lambda: initial.copy())
    pending = []
    unchanged = Counter()
    for raw in responses:
        cid = raw.stem
        batch, arm, _ = cid.split('_')
        response = search.read(raw)
        assert response['id'] == cid and response['http_status'] == 200
        params, removed = parse_candidate(response['content'], search.engine.normalize)
        previous = search.source(cid)
        if previous.exists():
            assert not removed and params == search.read(previous), cid
            unchanged[arm] += 1
            accepted[batch, arm].add(json.dumps(params, sort_keys=True))
        else:
            rejected = previous.with_name(f'{cid}_invalid.json')
            assert removed and rejected.is_file(), cid
            pending.append((cid, batch, arm, params, raw, rejected))

    recovered, metadata = Counter(), {}
    for cid, batch, arm, params, raw, rejected in pending:
        signature = json.dumps(params, sort_keys=True)
        assert signature not in accepted[batch, arm], f'Duplicate recovered configuration: {cid}'
        accepted[batch, arm].add(signature)
        recovered[arm] += 1
        metadata[cid] = {
            'batch': batch, 'arm': arm, 'parents': search.read(raw)['parents'],
            'original_rejection': search.read(rejected)['reason'],
            'removed_field': {'type': 'json_object'}, 'response_sha256': search.sha(raw),
        }

    output = RECOVERY / 'candidates'
    output.mkdir(parents=True, exist_ok=True)
    for cid, _, _, params, _, _ in pending:
        path = output / f'{cid}.json'
        if path.exists():
            assert search.read(path) == params, cid
        else:
            search.write(path, params)
        metadata[cid]['candidate_sha256'] = search.sha(path)
    summary = {
        'api_calls': 0, 'evaluation_status': 'recovered_not_evaluated', 'responses_checked': len(responses),
        'original_protocol_sha256': search.sha(ORIGINAL / 'protocol.json'),
        'unchanged_by_arm': dict(unchanged), 'recovered_by_arm': dict(recovered),
        'recovered': len(pending), 'candidates': metadata,
    }
    search.write(RECOVERY / 'manifest.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'candidates'}, indent=2))


if __name__ == '__main__':
    recover()
