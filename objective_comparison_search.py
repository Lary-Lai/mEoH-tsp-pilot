"""Run the preregistered quality-only and quality/speed search comparison."""
from dataclasses import asdict
import http.client
import itertools
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_objective_comparison as prep
from final_archive import Evaluation, freeze
import numpy as np

search, holdout, engine = prep.search, prep.holdout, prep.engine
read, write, sha = prep.read, prep.write, prep.sha
OUT = HERE / 'runs/objective_comparison01'
PLAN = OUT / 'protocol.json'
DATA = prep.DATA
ARMS = ('PLAIN', 'SO', 'PARETO')
MAX_ATTEMPTS = 36
MODEL = search.old.MODEL


def source(cid):
    if cid.startswith('OBJ'):
        return OUT / 'candidates' / f'{cid}.json'
    return prep.source(cid)


def stopped():
    return (OUT / 'STOP').exists() or search.MONITOR.dd2_running()


def prepare():
    for folder in ('raw', 'candidates', 'responses', 'checkpoints', 'reports'):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        frozen = read(PLAN)
        search.old.timing.verify(frozen)
        return frozen
    prep_path = prep.OUT / 'protocol.json'
    prepared = read(prep_path)
    search.old.timing.verify(prepared)
    assert prepared['status'] == 'ready'
    assert sha(prep.OUT / 'calibration.json') == prepared['calibration_sha256']
    starts = prepared['shared_start']
    assert len(starts) == 1 and prepared['evaluation_budget_per_arm_per_seed'] == 24
    base = read(source(starts[0]))
    plain = {}
    for i, seed in enumerate(prepared['search_seeds'], 1):
        params = prep.tuning.sample(seed, base) + prep.tuning.sample(seed + 10000, base)
        assert base not in params and len({json.dumps(p, sort_keys=True) for p in params}) == 24
        ids = [f'OBJ{i}_PLAIN_{j:02d}' for j in range(1, 25)]
        for cid, param in zip(ids, params):
            write(source(cid), param)
        plain[f'dev{i}'] = ids
    files = {**prepared['files'], str(prep_path): sha(prep_path),
             str(prep.OUT / 'calibration.json'): sha(prep.OUT / 'calibration.json'),
             str(Path(__file__)): sha(__file__)}
    files.update({str(source(cid)): sha(source(cid)) for ids in plain.values() for cid in ids})
    plan = {**prepared, 'plain_proposals': plain, 'model': MODEL, 'max_api_attempts_per_arm_seed': MAX_ATTEMPTS,
            'api_temperature': .8, 'api_max_output_tokens': 512, 'quality_targets': [prepared['selected_reference_iteration']],
            'budgets': search.pilot.CAPS, 'files': files}
    write(PLAN, plan)
    return plan


def request(cid, plan, parents, attempt, seed):
    path = OUT / 'responses' / f'{cid}.json'
    marker = OUT / 'checkpoints' / f'{cid}_submitted.json'
    lineage = [row.candidate_id for row in parents]
    if path.exists():
        saved = read(path)
        assert saved['parents'] == lineage
        return saved
    if marker.exists():
        raise RuntimeError(f'Previous request outcome is unresolved: {cid}')
    if not engine.KEY:
        raise RuntimeError('Missing locally configured API credentials')
    example = read(source(plan['shared_start'][0]))
    operator = ('Propose a local perturbation or recombination.' if attempt % 2 else
                'Explore a substantially different in-range numeric combination.')
    prompt = (
        'Generate one novel configuration for a fixed adaptive_distance heuristic in ACO on TSP400. '
        f'{operator} Select only numeric mix, rank_power, density_power, and integer k. '
        'The style must be adaptive_distance, rank_blend and far_floor must be zero. '
        'Return a single JSON object with exactly the example keys. Avoid repeating a parent. '
        f'Example: {json.dumps(example)}. Exact bounds: {json.dumps(plan["bounds"])}. '
        f'Parent parameters: {json.dumps([read(source(p)) for p in lineage])}. Proposal slot: {seed}/{attempt}.'
    )
    body = {'model': plan['model'], 'temperature': plan['api_temperature'],
            'max_tokens': plan['api_max_output_tokens'], 'thinking': {'type': 'disabled'},
            'response_format': {'type': 'json_object'}, 'messages': [{'role': 'user', 'content': prompt}]}
    headers = {'Authorization': 'Bearer ' + engine.KEY, 'Content-Type': 'application/json'}
    conn = http.client.HTTPSConnection('api.deepseek.com', timeout=180)
    try:
        for attempt_index in range(3):
            if stopped():
                raise SystemExit(2)
            try:
                conn.connect()
                break
            except OSError:
                conn.close()
                if attempt_index == 2:
                    raise
                time.sleep(3)
        write(marker, {'parents': lineage, 'prompt': prompt})
        conn.request('POST', '/v1/chat/completions', json.dumps(body), headers)
        reply = conn.getresponse()
        payload = json.loads(reply.read())
    finally:
        conn.close()
    row = {'id': cid, 'parents': lineage, 'status': reply.status, 'model': payload.get('model'),
           'content': (payload.get('choices') or [{}])[0].get('message', {}).get('content', ''),
           'usage': payload.get('usage', {})}
    write(path, row)
    return row


def reference(case, points, plan, models, solve, aco):
    path = OUT / 'raw' / f'{case["id"]}_reference.json'
    if not path.exists():
        seed = case['seed']
        baseline = solve(points, seed, models['B0'], aco, max_iterations=40)['fixed']['40']['objective']
        level = plan['selected_reference_iteration']
        run = solve(points, seed + 91373, models['SO_05'], aco, max_iterations=level)
        write(path, {'baseline': baseline, 'targets': {str(level): run['trace'][level - 1]['objective']}})
    return read(path)


def evaluate(cid, cases, data, plan, references, solve, aco):
    models = {cid: engine.model(cid)}
    inputs = {**plan, 'ids': [cid]}
    records = []
    for case in cases:
        if stopped():
            raise SystemExit(2)
        alias = {**case, 'id': f'{case["id"]}_{cid}'}
        path = OUT / 'raw' / f'{alias["id"]}_reference.json'
        expected = references[case['id']]
        if path.exists():
            assert read(path) == expected
        else:
            write(path, expected)
        row = holdout.measure(alias, data[case['id']], models, inputs, solve, aco)
        records.append(row['records'][cid])
    level = str(plan['selected_reference_iteration'])
    gaps = {cap: float(np.mean([r['gap'][cap] for r in records])) for cap in plan['budgets']}
    targets = [r['targets'][level] for r in records]
    return Evaluation(cid, gaps['2s'], float(np.mean([t['seconds'] for t in targets]))), {
        'gaps': gaps, 'hits': sum(t['hit'] for t in targets), 'cases': len(cases)}


def checkpoint(rows, metrics, shared):
    new = [row for row in rows if row.candidate_id not in shared]
    return {'effective': len(new), 'evaluations': [{**asdict(r), **metrics[r.candidate_id]} for r in rows],
            'nominees': freeze(new, capacity=3)}


def run_batch(i, cases, data, plan, solve, aco):
    name = f'dev{i}'
    summary = OUT / 'reports' / f'{name}.json'
    if summary.exists():
        return read(summary)
    models = {cid: engine.model(cid) for cid in ('B0', 'SO_05')}
    references = {case['id']: reference(case, data[case['id']], plan, models, solve, aco) for case in cases}
    common, metrics = [], {}
    for cid in dict.fromkeys([*plan['shared_start'], *plan['references']]):
        row, metrics[cid] = evaluate(cid, cases, data, plan, references, solve, aco)
        common.append(row)
    starts = [row for row in common if row.candidate_id in plan['shared_start']]
    pool = {arm: starts.copy() for arm in ARMS}
    signatures = {arm: [read(source(cid)) for cid in plan['shared_start']] for arm in ARMS}
    saved = {arm: {} for arm in ARMS}
    orders = list(itertools.permutations(ARMS))
    total = plan['evaluation_budget_per_arm_per_seed']
    for attempt in range(1, plan['max_api_attempts_per_arm_seed'] + 1):
        for arm in orders[(i + attempt - 2) % len(orders)]:
            valid = len(pool[arm]) - len(starts)
            if valid >= total:
                continue
            if stopped():
                raise SystemExit(2)
            cid = f'OBJ{i}_{arm}_{attempt:02d}'
            if arm != 'PLAIN':
                selected = prep.parents(arm, pool[arm])
                lineage = selected if len(selected) == 2 else [starts[0], starts[0]]
                reply = request(cid, plan, lineage, attempt, plan['search_seeds'][i - 1])
                if reply['status'] != 200 or reply['model'] != plan['model']:
                    raise RuntimeError(f'API response must be reviewed for {cid} (HTTP {reply["status"]})')
                try:
                    params, _ = prep.validate_proposal(reply['content'])
                    if params in signatures[arm]:
                        raise ValueError('Duplicate within arm and seed')
                except (ValueError, TypeError) as exc:
                    write(OUT / 'candidates' / f'{cid}_invalid.json', {'reason': str(exc)})
                    print(f'{cid} skipped ({valid}/{total} valid): {exc}', flush=True)
                    continue
                path = source(cid)
                if path.exists():
                    assert read(path) == params
                else:
                    write(path, params)
            elif attempt > len(plan['plain_proposals'][name]):
                raise RuntimeError('Frozen ordinary-tuning pool exhausted')
            params = read(source(cid))
            row, metrics[cid] = evaluate(cid, cases, data, plan, references, solve, aco)
            pool[arm].append(row)
            signatures[arm].append(params)
            valid += 1
            if valid in plan['evaluation_checkpoints']:
                point = checkpoint(pool[arm], metrics, plan['shared_start'])
                saved[arm][str(valid)] = point
                write(OUT / 'checkpoints' / f'{name}_{arm}_{valid}.json', point)
            write(OUT / 'state.json', {'status': 'searching', 'batch': name, 'last': cid,
                                      'effective_current_batch': {a: len(pool[a]) - len(starts) for a in ARMS}})
            print(f'{cid}: {valid}/{total} valid', flush=True)
        if all(len(pool[arm]) - len(starts) == total for arm in ARMS):
            break
    result = {'checkpoints': saved, 'effective': {arm: len(pool[arm]) - len(starts) for arm in ARMS},
              'controls': [{**asdict(row), **metrics[row.candidate_id]} for row in common]}
    write(summary, result)
    print(f'{name} complete: {result["effective"]}', flush=True)
    return result


def finalize(plan, reports):
    frozen, development = {}, []
    for batch, report in reports.items():
        frozen[batch] = {}
        development.extend((row['gap'], row['seconds']) for row in report['controls'])
        for arm, points in report['checkpoints'].items():
            frozen[batch][arm] = {turn: p['nominees']['selected'] for turn, p in points.items()}
            if points:
                final = points[max(points, key=int)]
                development.extend((r['gap'], r['seconds']) for r in final['evaluations'])
    ids = set(plan['references']) | {cid for batch in frozen.values() for arm in batch.values()
                                     for candidates in arm.values() for cid in candidates}
    data = np.asarray(development)
    record = {'batches': frozen, 'references': plan['references'],
              'sha256': {cid: sha(source(cid)) for cid in sorted(ids)},
              'normalization': {'low': data.min(0).tolist(), 'span': np.maximum(np.ptp(data, axis=0), 1e-12).tolist()}}
    path = OUT / 'frozen_nominees.json'
    if path.exists():
        assert read(path) == record
    else:
        write(path, record)
    api_calls = {}
    for arm in ARMS:
        saved = [read(p) for p in (OUT / 'responses').glob(f'*_{arm}_*.json')]
        api_calls[arm] = {'requests': len(saved), 'tokens': sum(row['usage'].get('total_tokens', 0) for row in saved)}
    write(OUT / 'search_summary.json', {'batches': {b: r['effective'] for b, r in reports.items()},
                                       'api': api_calls, 'frozen_profiles': len(ids)})
    write(OUT / 'state.json', {'status': 'search_completed', 'batches': len(reports)})
    print(f'Search complete: {len(ids)} holdout profiles frozen', flush=True)


def run():
    plan = prepare()
    engine.source = source
    holdout.OUT = OUT
    solve, aco = search.old.roco.old.fd.fc.setup()
    solve(np.random.default_rng(84).random((40, 2)), 84, engine.model('B0'), aco, max_iterations=2)
    reports = {}
    with np.load(DATA) as data:
        for i in range(1, len(plan['search_seeds']) + 1):
            name = f'dev{i}'
            reports[name] = run_batch(i, plan['cases'][name], data, plan, solve, aco)
    finalize(plan, reports)


if __name__ == '__main__':
    run()
