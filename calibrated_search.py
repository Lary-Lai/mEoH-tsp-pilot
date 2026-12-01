"""Equal-budget search using calibrated time to reach a useful solution."""
from dataclasses import asdict
import http.client
import itertools
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import speed_calibration as calibration
from candidate_response import parse_candidate
from final_archive import Evaluation, freeze
import numpy as np

old, pilot, engine = calibration.online, calibration.pilot, calibration.engine
read, write, sha = calibration.read, calibration.write, calibration.sha
OUT = HERE / 'runs' / 'calibrated_search01'
DATA = OUT / 'datasets/search.npz'
BATCHES = 3
ROUNDS = 24
CHECKPOINTS = (12, 24)
TOTAL = BATCHES * len(old.ARMS) * ROUNDS
MAX_OUTPUT = 1024
MONITOR = old.roco.old.fd.monitor


def source(cid):
    return old.source(cid) if cid in old.INITIAL or cid == 'B0' else OUT / 'candidates' / f'{cid}.json'


def stopped():
    return (OUT / 'STOP').exists() or MONITOR.dd2_running()


def prepare():
    for folder in ('datasets', 'responses', 'checkpoints', 'raw', 'candidates', 'reports'):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    path = OUT / 'protocol.json'
    if path.exists():
        protocol = read(path)
        old.timing.verify(protocol)
        return protocol
    cal_path = calibration.OUT / 'summary.json'
    cal_plan = calibration.OUT / 'protocol.json'
    old.timing.verify(read(cal_plan))
    selected = read(cal_path)['selected_iterations']
    if not selected or len(selected) != 2:
        raise RuntimeError('Calibration did not yield two distinguishable quality targets')
    original_plan = old.OUT / 'protocol.json'
    original = read(original_plan)
    old.timing.verify(original)
    cases = old.timing.datasets(DATA, {f'batch{i}': 1 for i in range(1, BATCHES + 1)}, 5226113000)
    with np.load(DATA) as archive:
        new = {x.tobytes() for x in archive.values()}
    previous = [p for p in HERE.glob('runs/*/datasets/*.npz') if p != DATA]
    for data in previous:
        with np.load(data) as archive:
            assert not new & {item.tobytes() for item in archive.values()}, data
    paths = [Path(__file__), HERE / 'speed_calibration.py', HERE / 'candidate_response.py',
             original_plan, cal_path, cal_plan, DATA, *(source(cid) for cid in old.INITIAL + ['B0'])]
    paths.extend(Path(p) for p in original['files'])
    plan = {
        'model': old.MODEL, 'initial': old.INITIAL, 'references': old.STRONG, 'arms': old.ARMS,
        'batches': BATCHES, 'rounds_per_arm_batch': ROUNDS, 'total_api_calls': TOTAL, 'cases': cases,
        'quality_targets': selected, 'caps': pilot.CAPS, 'archive_checkpoints': list(CHECKPOINTS),
        'quality': 'B0@40-normalized gap at 5.09 seconds; also report equal-time gaps at 2 and 3.5 seconds.',
        'speed': 'Average first completed time to two case-specific SO_05 quality targets from fixed iterations and a separate seed; misses charged 5.09s. Report hit rates and iteration-12 cost separately.',
        'fairness': 'Same starting pool, capped ACO, cases, solver seed, generation schema, model, calls and comparison thresholds. Only working population and parent choice differ; arm order rotated.',
        'screen': 'Quality: beat strongest common reference at same deadline by >=0.25 pp and on >=3/4 cases. Speed: at least 10% faster on pooled targets than fastest strong reference, hits no fewer, and final gap loss versus best 5.09s reference <=0.25 pp. Screening outcomes require independent validation.',
        'files': {str(p): sha(p) for p in paths},
    }
    write(path, plan)
    return plan


def response(cid, turn, parents, history, measured):
    path = OUT / 'responses' / f'{cid}.json'
    marker = OUT / 'checkpoints' / f'{cid}_submitted.json'
    lineage = [row.candidate_id for row in parents]
    if path.exists():
        row = read(path)
        assert row['parents'] == lineage
        return row
    if marker.exists():
        raise RuntimeError(f'Unconfirmed request outcome: {cid}')
    if not engine.KEY:
        raise RuntimeError('DeepSeek credentials unavailable')
    example = {'style': 'original', **old.roco.old.prior.INITIAL['SO_05']}
    feedback = [
        {'configuration': engine.parameters(row.candidate_id), 'gap_at_5_09s': round(row.gap, 5),
         'mean_time_to_quality_seconds': round(row.seconds, 5),
         'target_hit_rate': measured[row.candidate_id]['hit_rate']} for row in parents]
    directions = 'Refine or recombine the parents.' if turn % 2 else 'Try a structurally different scoring rule.'
    prompt = (
        f'Propose one distinct bounded static edge-scoring heuristic for fixed ACO on TSP400. {directions} '
        'Lower gap and lower time to quality are better. Output one JSON object with exactly the example keys. '
        'Styles: original reciprocal distance and bidirectional rank; local_scale rescales distance by local density; '
        'mutual_neighbors rewards mutual local edges; geometric_rank combines directed ranks geometrically; '
        'rank_asymmetry penalizes unequal ranks; adaptive_distance rescales distance by local radius; '
        'intersection rewards shared neighbors; density_blend rewards local edges and penalizes density mismatch. '
        f'Example JSON: {json.dumps(example)}\nNumeric bounds: {json.dumps(old.roco.old.prior.BOUNDS)}\n'
        f'Parents and feedback: {json.dumps(feedback)}\n'
        f'Avoid these configurations: {json.dumps([engine.parameters(row.candidate_id) for row in history])}'
    )
    body = {'model': old.MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': .8,
            'max_tokens': MAX_OUTPUT, 'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'}}
    headers = {'Authorization': 'Bearer ' + engine.KEY, 'Content-Type': 'application/json'}
    connection = http.client.HTTPSConnection('api.deepseek.com', timeout=180)
    try:
        for attempt in range(3):
            if stopped():
                raise SystemExit(2)
            try:
                connection.connect()
                break
            except OSError:
                connection.close()
                if attempt == 2:
                    raise
                time.sleep(3)
        write(marker, {'parents': lineage, 'prompt': prompt})
        connection.request('POST', '/v1/chat/completions', json.dumps(body), headers)
        reply = connection.getresponse()
        payload = json.loads(reply.read())
    finally:
        connection.close()
    row = {'id': cid, 'parents': lineage, 'http_status': reply.status, 'model': payload.get('model'),
           'usage': payload.get('usage', {}), 'content': (payload.get('choices') or [{}])[0].get('message', {}).get('content', '')}
    write(path, row)
    return row


def refs(cases, arrays, solve, aco, levels):
    result = []
    base = engine.model('B0')
    for case in cases:
        if stopped():
            raise SystemExit(2)
        name, seed = case['id'], case['seed']
        path = OUT / 'raw' / f'{name}_reference.json'
        if not path.exists():
            baseline = solve(arrays[name], seed, base, aco, max_iterations=40)['fixed']['40']['objective']
            targets = calibration.quality_targets(arrays[name], seed, solve, aco, levels)
            write(path, {'case': case, 'baseline': baseline, 'targets': targets})
        result.append(read(path))
    return result


def evaluate(cid, references, arrays, solve, aco):
    fn = engine.model(cid)
    rows = []
    for reference in references:
        case, base = reference['case'], reference['baseline']
        name, seed = case['id'], case['seed']
        path = OUT / 'raw' / f'{name}_{cid}.json'
        if not path.exists():
            for attempt in range(20):
                if stopped():
                    raise SystemExit(2)
                trial = path.with_name(f'{path.stem}_attempt{attempt:02d}.json')
                if trial.exists():
                    row = read(trial)
                else:
                    a = MONITOR.ticks()
                    run = calibration.timed(arrays[name], seed, fn, solve, aco)
                    b = MONITOR.ticks()
                    busy = 1 - (b[0] - a[0]) / max(1, b[1] - a[1])
                    row = {'valid': busy <= .25 and not stopped(), 'busy': busy,
                           'seconds12': run['trace'][11]['seconds'],
                           'targets': calibration.attainment(run, reference['targets']),
                           'gap': {k: 100 * (x['snapshot']['objective'] / base - 1) for k, x in run['timed'].items()},
                           'routes': {k: run['routes'][x['snapshot']['route_key']] for k, x in run['timed'].items()}}
                    write(trial, row)
                if row['valid']:
                    write(path, row)
                    break
            else:
                raise RuntimeError(f'Timing remained noisy: {name}/{cid}')
        rows.append(read(path))
    targets = [x for row in rows for x in row['targets'].values()]
    gaps = {deadline: [r['gap'][deadline] for r in rows] for deadline in pilot.CAPS}
    means = {deadline: float(np.mean(values)) for deadline, values in gaps.items()}
    stats = {'gap_by_case': gaps, 'mean_gaps': means,
             'hit_rate': float(np.mean([x['hit'] for x in targets])),
             'seconds12': float(np.mean([r['seconds12'] for r in rows]))}
    row = Evaluation(cid, means['5.09s'], float(np.mean([x['seconds'] for x in targets])))
    return row, stats


def snapshot(history, population, stats, refs_ids):
    new = [r for r in history if r.candidate_id not in old.INITIAL]
    by_id = {r.candidate_id: r for r in history}
    fastest = min((by_id[cid] for cid in refs_ids), key=lambda r: (r.seconds, r.gap, r.candidate_id))
    strongest = {cap: min(refs_ids, key=lambda cid: (stats[cid]['mean_gaps'][cap], cid)) for cap in pilot.CAPS}
    quality, speed = {}, []
    for cap, ref in strongest.items():
        baseline = np.asarray(stats[ref]['gap_by_case'][cap])
        comparisons = []
        for row in new:
            diff = np.asarray(stats[row.candidate_id]['gap_by_case'][cap]) - baseline
            comparisons.append({'id': row.candidate_id, 'delta_pp': float(diff.mean()), 'wins': int(sum(diff < 0))})
        comparisons.sort(key=lambda r: (r['delta_pp'], r['id']))
        quality[cap] = {'reference': ref, 'best': comparisons[0] if comparisons else None,
                        'qualified': [x for x in comparisons if x['delta_pp'] <= -.25 and x['wins'] >= 3]}
    best_gap = by_id[strongest['5.09s']].gap
    for row in new:
        count = stats[row.candidate_id]['hit_rate']
        ratio = row.seconds / fastest.seconds
        if ratio <= .90 and count >= stats[fastest.candidate_id]['hit_rate'] and row.gap - best_gap <= .25:
            speed.append({'id': row.candidate_id, 'ratio': ratio, 'gap_delta_pp': row.gap - best_gap, 'hit_rate': count})
    return {'new': len(new), 'evaluations': [{**asdict(row), **stats[row.candidate_id]} for row in history],
            'working': [row.candidate_id for row in population], 'front': freeze(history, old.NOMINEES),
            'new_archive': freeze(new, old.NOMINEES), 'equal_time_quality': quality,
            'speed_reference': fastest.candidate_id, 'speed_qualified': speed}


def summarize(protocol, reports):
    selection = {}
    ledger = {}
    for batch, checkpoints in reports.items():
        selection[batch] = {}
        for turn, report in checkpoints.items():
            selection[batch][turn] = {arm: row['new_archive']['selected'] for arm, row in report.items()}
    for arm in old.ARMS:
        calls = [read(path) for path in (OUT / 'responses').glob(f'*_{arm}_*.json')]
        assert len(calls) == BATCHES * ROUNDS and all(r['http_status'] == 200 for r in calls)
        ledger[arm] = {'calls': len(calls), 'tokens': sum(r['usage'].get('total_tokens', 0) for r in calls),
                       'valid_new': sum(checkpoints[str(ROUNDS)][arm]['new'] for checkpoints in reports.values())}
    ids = {cid for batch in selection.values() for point in batch.values()
           for candidates in point.values() for cid in candidates} | set(protocol['references'])
    write(OUT / 'frozen_nominees.json', {'batches': selection, 'references': protocol['references'],
                                        'candidate_sha256': {cid: sha(source(cid)) for cid in sorted(ids)}})
    write(OUT / 'reports/search_summary.json', {'calls': TOTAL, 'ledger': ledger,
                                                'quality_targets': protocol['quality_targets'],
                                                'batches': reports, 'screening_only': True})
    write(OUT / 'checkpoints/state.json', {'status': 'completed', 'responses': TOTAL})
    print('Calibrated expanded search complete', flush=True)


def run():
    protocol = prepare()
    engine.source = source
    solve, aco = old.roco.old.fd.fc.setup()
    solve(np.random.default_rng(64).random((40, 2)), 64, engine.model('B0'), aco, max_iterations=2)
    orders = list(itertools.permutations(old.ARMS))
    reports = {}
    with np.load(DATA) as arrays:
        for n, (batch, cases) in enumerate(protocol['cases'].items(), 1):
            report_path = OUT / 'reports' / f'{batch}.json'
            if report_path.exists():
                reports[batch] = read(report_path)
                continue
            references = refs(cases, arrays, solve, aco, protocol['quality_targets'])
            initial = old.INITIAL.copy()
            random.Random(762 + n).shuffle(initial)
            measured = {}
            common = []
            for cid in initial:
                row, measured[cid] = evaluate(cid, references, arrays, solve, aco)
                common.append(row)
            histories = {arm: common.copy() for arm in old.ARMS}
            working = {arm: old.survivors(arm, common) for arm in old.ARMS}
            points = {}
            for turn in range(1, ROUNDS + 1):
                for arm in orders[(n + turn - 2) % len(orders)]:
                    if stopped():
                        raise SystemExit(2)
                    cid = f'C{n}_{arm}_{turn:02d}'
                    parents = old.choose(arm, working[arm], 521000 + n * 100 + turn, turn)
                    reply = response(cid, turn, parents, histories[arm], measured)
                    if reply['http_status'] != 200 or reply['model'] != protocol['model']:
                        raise RuntimeError(f'Unexpected HTTP/model response for {cid}: {reply["http_status"]}')
                    try:
                        params, _ = parse_candidate(reply['content'], engine.normalize)
                        if params in [engine.parameters(r.candidate_id) for r in histories[arm]]:
                            raise ValueError('Duplicate configuration within arm')
                    except (TypeError, ValueError) as exc:
                        write(OUT / 'candidates' / f'{cid}_invalid.json', {'reason': str(exc)})
                    else:
                        write(source(cid), params)
                        row, measured[cid] = evaluate(cid, references, arrays, solve, aco)
                        histories[arm].append(row)
                        working[arm] = old.survivors(arm, [*working[arm], row])
                    count = len(list((OUT / 'responses').glob('*.json')))
                    write(OUT / 'checkpoints/state.json', {'status': 'running', 'batch': n, 'last': cid, 'responses': count})
                    print(f'{cid} saved ({count}/{TOTAL})', flush=True)
                if turn in CHECKPOINTS:
                    points[str(turn)] = {arm: snapshot(histories[arm], working[arm], measured, protocol['references'])
                                         for arm in old.ARMS}
                    write(OUT / 'reports' / f'{batch}_turn{turn}.json', points[str(turn)])
                    print(f'{batch} checkpoint {turn} saved', flush=True)
            reports[batch] = points
            write(report_path, points)
    summarize(protocol, reports)


if __name__ == '__main__':
    run()
