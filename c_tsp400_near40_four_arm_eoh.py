"""Run equal-slot search with the confirmed TSP400 ant/width configuration."""
import http.client
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_block2_two_scale_eoh as prior
import c_fae_tsp400_local_neighborhood as speed_run
import c_tsp400_joint_mutation_pilot as mutation_pilot

p = prior.p
ROOT = speed_run.OUT.with_name('20261213_TSP400_近邻40四组等预算EoH')
START = 'ants16_near40'
SCALES = (400,)


def prepare(output, smoke):
    protocol, data = output/'protocol.json', output/'cases.npz'
    if protocol.exists():
        plan = p.read(protocol)
        p.base.timing.verify(plan)
        return plan
    original = p.read(speed_run.PLAN)
    p.base.timing.verify(original)
    result_path = speed_run.OUT/'summary.json'
    result = p.read(result_path)
    assert p.read(speed_run.STATE)['status'] == 'completed'
    assert result['frozen']['protocol_sha256'] == p.sha(speed_run.PLAN)
    assert result['holdout']['comparisons'][START]['promotion_supported']
    candidate = result['frozen']['configs'][START]
    assert candidate == original['configs'][START]
    assert (candidate['construction_ants'], candidate['amount'], candidate['k']) == (16, 40, 9)
    assert original['return_caps'] == {'fast': 1.25, 'quality': 2.}
    pilot_summary = mutation_pilot.OUT/'summary.json'
    pilot = p.read(pilot_summary)
    assert p.read(mutation_pilot.STATE)['status'] == 'completed'
    assert pilot['protocol_sha256'] == p.sha(mutation_pilot.PLAN)
    last_online = prior.ROOT/'online'/'protocol.json'
    last = p.read(last_online)

    reps = ['pair1'] if smoke else ['pair1', 'pair2']
    partitions = {**dict.fromkeys(reps, 1), **{rep+'_rerank': 2 for rep in reps}, 'holdout': 1 if smoke else 6}
    maps = p.base.timing.datasets(data, partitions, 14126121300 if smoke else 14226121300)
    with p.np.load(data, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == (16 if smoke else 48)
    history = {path.resolve() for path in ROOT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history - {data.resolve()}):
        with p.np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2556121301)
    for index, (phase, group) in enumerate(maps.items()):
        assert sorted(c['dist'] for c in group) == sorted(p.base.DIST * partitions[phase])
        rng.shuffle(group)
        for j, case in enumerate(group):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['scale'] = 400
            offset = (2556121500 if smoke else 2556124500)+100*index+2*j
            case['solver_seeds'] = [offset, offset+1] if phase == 'holdout' else [offset]
    files = [Path(__file__), data, speed_run.PLAN, result_path, speed_run.OUT/'frozen_finalists.json',
             mutation_pilot.PLAN, pilot_summary, last_online, Path(prior.__file__),
             Path(prior.comparison.__file__), p.search.calibration.previous.DATA]
    plan = {**original, 'files': {**original['files'], **{str(path): p.sha(path) for path in files}},
            'maps': maps, 'scales': list(SCALES), 'seed_ids': [START], 'arms': list(prior.ARMS),
            'rounds': 2 if smoke else 8, 'mode': 'smoke' if smoke else 'online',
            'search_seeds': {rep: 2556121700+i for i, rep in enumerate(reps)},
            'rerank_per_role': 2, 'model': last['model'], 'temperature': last['temperature'],
            'token_budget_per_call': last['token_budget_per_call'], 'numeric_bounds': last['numeric_bounds'],
            'axes': {**last['axes'], 'amount': [32, 36, 40, 44], 'construction_ants': [12, 14, 16, 18]},
            'menu_branches': last['menu_branches'], 'gates': {**last['gates'], 'min_positive_repeats': 2},
            'bootstrap_draws': 1000 if smoke else 20000, 'bootstrap_seed': 2556121302,
            'speed_score': 'Actual fast return wall time, including timeout, relative to the common TSP400 reference.',
            'quality_score': 'Two-second route gap on TSP400.',
            'budget': 'Two paired searches of eight slots per arm. Joint mutation menu option is shared by all four arms.',
            'additional_gain': 'Pilot go-ahead requires both searches to clear practical gain versus the start and '
                               'to beat the other three arms in the same role with paired interval above zero.',
            'role_guards': last['role_guards'], 'api_calls': 0}
    p.write(protocol, plan)
    return plan


def propose(folder, arm, step, parents, menu, configs, scores, plan, key):
    if plan['mode'] == 'smoke':
        return prior.propose(folder, arm, step, parents, menu, configs, scores, plan, key)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'{step:02}_{arm}.json'
    marker = path.with_suffix('.submitted')
    identity = {'parents': parents, 'menu': [item['id'] for item in menu], 'model': plan['model']}
    if path.exists():
        receipt = p.read(path)
        assert receipt['identity'] == identity
        if receipt['status'] in (401,402,403,429):
            raise InterruptedError(f'API HTTP {receipt["status"]} requires review: {path.name}')
        return receipt['selected']
    if marker.exists():
        raise InterruptedError(f'API submission needs reconciliation: {marker.name}')
    feedback = [{'spec': configs[cid], 'metrics': scores[cid]} for cid in parents]
    prompt = ('Choose one legal TSP400 heuristic from the supplied options. Lower actual fast return time ratio T '
              'and lower two-second route gap Q are preferred; maintain fast hit rate H and returned quality F. '
              'Return only JSON with integer choice (zero-based). '
              + json.dumps({'parents': feedback, 'options': [item['spec'] for item in menu]}))
    body = {'model': plan['model'], 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': plan['token_budget_per_call'], 'temperature': plan['temperature'],
            'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'}}
    with_response = http.client.HTTPSConnection('api.deepseek.com', timeout=180)
    try:
        with_response.connect()
        p.write(marker, identity)
        with_response.request('POST', '/v1/chat/completions', json.dumps(body),
                              {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
        response = with_response.getresponse()
        status = response.status
        try:
            payload = json.loads(response.read())
        except ValueError:
            payload = {}
    finally:
        with_response.close()
    selected = None
    if status == 200:
        try:
            choice = json.loads(payload['choices'][0]['message']['content'])['choice']
            if type(choice) is int and 0 <= choice < len(menu):
                selected = choice
        except (IndexError, KeyError, TypeError, ValueError):
            pass
    p.write(path, {'identity': identity, 'status': status, 'usage': payload.get('usage', {}), 'selected': selected})
    if status in (401,402,403,429):
        raise InterruptedError(f'API returned HTTP {status}; paid run paused.')
    return selected


def verify_solver(meter, plan, output):
    verify = p.bind(prior.verify_solver, START=START, SCALES=SCALES,
                    base=SimpleNamespace(trajectory=prior.trajectory))
    config = {**plan['configs'][START], 'return_mode': 'quality'}
    verify(meter, {**plan, 'configs': {**plan['configs'], 'block2_quality': config}}, output)


if __name__ == '__main__':
    measure = p.bind(prior.measure, START=START, SCALES=SCALES)
    eligible = p.bind(prior.eligible, START=START)
    confirm = p.bind(prior.confirmation, START=START, SCALES=SCALES, measure=measure, eligible=eligible)
    execute = p.bind(prior.execute, ROOT=ROOT, measure=measure, eligible=eligible, confirmation=confirm,
                     menu_for=p.bind(prior.menu_for, START=START), propose=propose, verify_solver=verify_solver)
    p.bind(prior.main, ROOT=ROOT, prepare=prepare, execute=execute)()
