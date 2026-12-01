"""Equal-budget adaptive search with shared final candidate selection."""
import http.client
import itertools
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot
import numpy as np

from final_archive import Evaluation, freeze
from meoh_adapter import Function, structure
from vendor.meoh_population import Population

roco = pilot.roco
engine, timing = roco.engine, roco.timing
read, write, sha = pilot.read, pilot.write, pilot.sha
OUT = HERE / 'runs' / 'online01'
ARMS = ('SO', 'PARETO', 'MEOH')
INITIAL = roco.INITIAL
CAPACITY = 4
NOMINEES = 3
BATCHES = 3
ROUNDS = 12
STRONG = roco.STRONG
MODEL = roco.old.prior.MODEL
CUTOFF = pilot.CAPS['5.09s']


def source(cid):
    return roco.source(cid) if cid in INITIAL or cid == 'B0' else OUT / 'candidates' / f'{cid}.json'


def prepare():
    for name in ('datasets', 'checkpoints', 'raw', 'responses', 'candidates', 'reports'):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    plan = OUT / 'protocol.json'
    if plan.exists():
        protocol = read(plan)
        timing.verify(protocol)
        return protocol
    timing.verify(read(roco.OUT / 'protocol/search.json'))
    data = OUT / 'datasets' / 'search.npz'
    parts = {f'batch{n}': 1 for n in range(1, BATCHES + 1)}
    cases = timing.datasets(data, parts, 4926113000)
    earlier = HERE / 'runs/pilot01/datasets/cases.npz'
    with np.load(data) as new, np.load(earlier) as old:
        assert not {x.tobytes() for x in new.values()} & {x.tobytes() for x in old.values()}
    paths = [Path(__file__), HERE / 'pilot.py', HERE / 'meoh_adapter.py', HERE / 'final_archive.py',
             HERE / 'vendor/meoh_population.py', data, *(source(cid) for cid in INITIAL + ['B0'])]
    paths.extend(Path(p) for p in read(roco.OUT / 'protocol/search.json')['files'])
    protocol = {'cases': cases, 'initial': INITIAL, 'controls': STRONG, 'arms': ARMS, 'calls_per_arm': 36,
                'batches': BATCHES, 'rounds': ROUNDS, 'model': MODEL, 'upstream_commit': pilot.UPSTREAM,
                'evaluation': 'Normalized gap at 5.09 s and elapsed seconds through ACO iteration 12. Any-time quality also sampled at 2 and 3.5 s. Serial single-thread paired seeds.',
                'generation': 'Same prompt, temperature, operators, output schema and budget. One proposal per call slot. Rotate through all six arm orders.',
                'selection': 'SO: rank by gap. PARETO: Pareto tiers with endpoint priority. MEOH: upstream dominance and structure selection. All keep 4 working candidates; 8 common initial seeds are fully evaluated.',
                'freezing': 'Up to 3 distinct nondominated new candidates from each complete paid history with common endpoint priority. Report full history front including initial controls separately.',
                'files': {str(p): sha(p) for p in paths}}
    write(plan, protocol)
    return protocol


def request(cid, turn, parents, history):
    path = OUT / 'responses' / f'{cid}.json'
    marker = OUT / 'checkpoints' / f'{cid}_submitted.json'
    ids = [row.candidate_id for row in parents]
    if path.exists():
        row = read(path)
        assert row['parents'] == ids
        return row
    if marker.exists():
        raise RuntimeError(f'Unconfirmed request outcome: {cid}')
    if not engine.KEY:
        raise RuntimeError('DeepSeek credentials unavailable')

    feedback = [{'parameters': engine.parameters(row.candidate_id), 'gap_at_5_09s': row.gap,
                 'seconds_to_complete_12_iterations': row.seconds} for row in parents]
    avoid = [engine.parameters(row.candidate_id) for row in history]
    directions = 'Refine or recombine the parents.' if turn % 2 else 'Try a structurally different scoring rule.'
    prompt = (
        'Generate one distinct bounded static edge-scoring heuristic for fixed ACO on TSP400. '
        f'{directions} Lower gap and lower seconds are better. Return a JSON object with style and six numeric keys. '
        'Styles: original reciprocal distance and reciprocal bidirectional rank; local_scale rescales distance by local density; '
        'mutual_neighbors rewards mutual local edges; geometric_rank combines directed ranks geometrically; '
        'rank_asymmetry penalizes unequal directed ranks; adaptive_distance rescales distance by local radius; '
        'intersection rewards shared neighbors; density_blend rewards local edges and penalizes density mismatch. '
        f'Bounds: {json.dumps(roco.old.prior.BOUNDS)}\n'
        f'Parents: {json.dumps(feedback)}\nAvoid existing configurations: {json.dumps(avoid)}'
    )
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': .8, 'max_tokens': 1024,
            'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'}}
    headers = {'Authorization': 'Bearer ' + engine.KEY, 'Content-Type': 'application/json'}
    with_connection = http.client.HTTPSConnection('api.deepseek.com', timeout=180)
    try:
        # Connect before marking submission, so a connection failure is safe to retry.
        with_connection.connect()
        write(marker, {'parents': ids, 'prompt': prompt})
        with_connection.request('POST', '/v1/chat/completions', json.dumps(body), headers)
        reply = with_connection.getresponse()
        payload = json.loads(reply.read())
    finally:
        with_connection.close()
    row = {'id': cid, 'parents': ids, 'http_status': reply.status, 'model': payload.get('model'),
           'usage': payload.get('usage', {}),
           'content': (payload.get('choices') or [{}])[0].get('message', {}).get('content', '')}
    write(path, row)
    return row


def stopped():
    return (OUT / 'STOP').exists() or roco.old.fd.monitor.dd2_running()


def evaluate(cid, refs, arrays, solve, aco):
    fn = engine.model(cid)
    snapshots = []
    monitor = roco.old.fd.monitor
    for case, base in refs:
        case_id, seed = case['id'], case['seed']
        name = f'{case_id}_{cid}'
        path = OUT / 'raw' / f'{name}.json'
        if not path.exists():
            for attempt in range(20):
                if stopped():
                    raise SystemExit(2)
                trial = OUT / 'raw' / f'{name}_attempt{attempt:02d}.json'
                if trial.exists():
                    row = read(trial)
                else:
                    a = monitor.ticks()
                    run = solve(arrays[case_id], seed, fn, aco, deadlines=pilot.CAPS, max_iterations=12)
                    b = monitor.ticks()
                    busy = 1 - (b[0] - a[0]) / max(1, b[1] - a[1])
                    row = {'busy': busy, 'valid': busy <= .25 and not stopped(), 'seconds12': run['trace'][11]['seconds'],
                           'gap': {key: 100 * (entry['snapshot']['objective'] / base - 1)
                                   for key, entry in run['timed'].items()},
                           'routes': {key: run['routes'][entry['snapshot']['route_key']]
                                      for key, entry in run['timed'].items()}}
                    write(trial, row)
                if row['valid']:
                    write(path, row)
                    break
            else:
                raise RuntimeError(f'Timing remained noisy: {name}')
        snapshots.append(read(path))
    return Evaluation(cid, float(np.mean([r['gap']['5.09s'] for r in snapshots])),
                      float(np.mean([r['seconds12'] for r in snapshots])))


def ascending(row):
    return row.gap, row.seconds, row.candidate_id


def record(row):
    return Function(row.candidate_id, (-row.gap, -row.seconds), structure(engine.parameters(row.candidate_id)))


def survivors(arm, rows):
    if arm == 'SO':
        return sorted(rows, key=ascending)[:CAPACITY]
    lookup = {row.candidate_id: row for row in rows}
    if arm == 'PARETO':
        retained = []
        while len(retained) < min(CAPACITY, len(rows)):
            keep = freeze(lookup.values(), CAPACITY - len(retained))['selected']
            retained.extend(lookup.pop(cid) for cid in keep)
        return retained
    individuals = [record(row) for row in rows]
    population = Population(CAPACITY, pop=individuals[:-1])
    population.register_function(individuals[-1])
    assert len(population) == min(CAPACITY, len(rows))
    return [lookup[row.name] for row in population.population]


def choose(arm, pool, seed, turn):
    if arm != 'MEOH':
        return [pool[0], pool[1 if turn % 2 else 2]]
    by_id = {row.candidate_id: row for row in pool}
    rng = np.random.get_state()
    np.random.seed(seed)
    try:
        individuals = [record(row) for row in pool]
        first = Population(CAPACITY, pop=individuals).selection()
        second = Population(CAPACITY, pop=[x for x in individuals if x != first]).selection()
        return [by_id[first.name], by_id[second.name]]
    finally:
        np.random.set_state(rng)


def execute():
    from dataclasses import asdict

    protocol = prepare()
    solve, aco = roco.old.fd.fc.setup()
    solve(np.random.default_rng(63).random((40, 2)), 63, engine.model('B0'), aco, max_iterations=2)
    summaries = {}
    state = OUT / 'checkpoints' / 'state.json'
    orders = list(itertools.permutations(ARMS))
    with np.load(OUT / 'datasets' / 'search.npz') as arrays:
        for n, (batch, cases) in enumerate(protocol['cases'].items(), 1):
            report = OUT / 'reports' / f'{batch}.json'
            if report.exists():
                summaries[batch] = read(report)
                continue
            refs = []
            for case in cases:
                if stopped():
                    raise SystemExit(2)
                name = case['id']
                base_path = OUT / 'raw' / f'{name}_B0.json'
                if not base_path.exists():
                    run = solve(arrays[name], case['seed'], engine.model('B0'), aco, max_iterations=40)
                    write(base_path, {'length': run['fixed']['40']['objective']})
                refs.append((case, read(base_path)['length']))
            order = INITIAL.copy()
            random.Random(732 + n).shuffle(order)
            common = [evaluate(cid, refs, arrays, solve, aco) for cid in order]
            histories = {arm: common.copy() for arm in ARMS}
            working = {arm: survivors(arm, common) for arm in ARMS}
            for turn in range(1, ROUNDS + 1):
                for arm in orders[(turn + n - 2) % len(orders)]:
                    if stopped():
                        raise SystemExit(2)
                    cid = f'O{n}_{arm}_{turn:02d}'
                    parents = choose(arm, working[arm], 491000 + n * 100 + turn, turn)
                    reply = request(cid, turn, parents, histories[arm])
                    if reply['http_status'] != 200 or reply['model'] != MODEL:
                        raise RuntimeError(f'Unexpected API response for {cid}: HTTP {reply["http_status"]}')
                    try:
                        params = engine.normalize(json.loads(reply['content']))
                        if params in [engine.parameters(row.candidate_id) for row in histories[arm]]:
                            raise ValueError('Duplicate configuration within arm')
                    except (ValueError, TypeError) as error:
                        write(OUT / 'candidates' / f'{cid}_invalid.json', {'reason': str(error)})
                    else:
                        write(source(cid), params)
                        row = evaluate(cid, refs, arrays, solve, aco)
                        histories[arm].append(row)
                        working[arm] = survivors(arm, [*working[arm], row])
                    count = len(list((OUT / 'responses').glob('*.json')))
                    write(state, {'status': 'running', 'batch': n, 'last': cid, 'responses': count})
                    print(f'{cid} saved ({count}/108 requests)', flush=True)
            summaries[batch] = {}
            for arm, pool in histories.items():
                new = [row for row in pool if row.candidate_id not in INITIAL]
                summaries[batch][arm] = {'new': len(new), 'evaluations': [asdict(row) for row in pool],
                                         'working': [row.candidate_id for row in working[arm]],
                                         'archive': freeze(pool, NOMINEES), 'new_archive': freeze(new, NOMINEES)}
            write(report, summaries[batch])
            print(f'{batch} complete', flush=True)

    per_batch = {batch: {arm: rr['new_archive']['selected'] for arm, rr in data.items()}
                 for batch, data in summaries.items()}
    ids = {cid for data in per_batch.values() for candidates in data.values() for cid in candidates} | set(STRONG)
    write(OUT / 'frozen_nominees.json', {'batches': per_batch, 'references': STRONG,
                                        'candidate_sha256': {cid: sha(source(cid)) for cid in sorted(ids)}})
    ledger = {}
    for arm in ARMS:
        calls = [read(p) for p in (OUT / 'responses').glob(f'*_{arm}_*.json')]
        assert len(calls) == 36 and all(row['http_status'] == 200 for row in calls)
        ledger[arm] = {'calls': len(calls), 'tokens': sum(r['usage'].get('total_tokens', 0) for r in calls),
                       'valid_new': sum(batch[arm]['new'] for batch in summaries.values())}
    write(OUT / 'reports' / 'search_summary.json', {'calls': 108, 'ledger': ledger,
                                                    'frozen_by_batch': per_batch, 'screening_only': True})
    write(state, {'status': 'completed', 'responses': 108})
    print('Three-arm search complete', flush=True)


if __name__ == '__main__':
    engine.source = source
    execute()
