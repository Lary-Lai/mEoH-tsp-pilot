"""Matched-budget EoH using actual fast and quality returns on TSP200 and TSP400."""
import argparse
from collections import Counter, defaultdict
import http.client
import json
import msvcrt
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_accelerated_four_arm_eoh as comparison
import c_quality_return_cross_scale as cross

base, p, fused = cross.previous, cross.p, cross.fused
ROOT = cross.OUT.with_name('20261210_single_block2_双规模四组等预算EoH')
ARMS, ROLES = comparison.ARMS, comparison.ROLES
SCALES = (200, 400)
START = 'single_block2'
MODES = ('fast', 'quality')
BRANCHES = ('width', 'ants', 'repair', 'late', 'numeric', 'combined')


def prepare(output, smoke):
    path, data = output/'protocol.json', output/'cases.npz'
    if path.exists():
        plan = p.read(path)
        p.base.timing.verify(plan)
        return plan
    source = p.read(cross.PLAN)
    p.base.timing.verify(source)
    transfer = p.read(cross.OUT/'summary.json')
    assert p.read(cross.STATE)['status'] == 'completed' and transfer['protocol_sha256'] == p.sha(cross.PLAN)
    assert transfer['scales']['200']['one_solver_two_modes_supported']
    result400 = p.read(base.OUT/'summary.json')
    assert result400['one_solver_two_modes_supported']
    assert result400['protocol_sha256'] == p.sha(base.PLAN)
    start = {key: value for key, value in source['configs']['block2_quality'].items()
             if key not in ('return_mode', 'block_sizes', 'relocate')}
    start.update(construction_ants=source['ants'], late_action='city2')
    assert source['configs']['block2_quality']['block_sizes'] == [2]
    assert source['return_caps'] == {'fast': 1.25, 'quality': 2.}
    repeats = ['pair1'] if smoke else [f'pair{i}' for i in range(1, 5)]
    partitions = {**dict.fromkeys(repeats, 1), **{rep + '_rerank': 2 for rep in repeats},
                  'holdout': 1 if smoke else 6}
    maps, arrays, rejected = {}, {}, []
    rng = random.Random(2456121001)
    for i, (partition, count) in enumerate(partitions.items()):
        cases = []
        for s, size in enumerate(SCALES):
            for d, dist in enumerate(p.base.DIST):
                for k in range(count):
                    cid = f'{partition}_{size}_{dist}_{k}'
                    seed = (13026121000 if smoke else 13126121000) + i*10000 + s*1000 + d*100 + k
                    for _ in range(128):
                        points = cross.coords(size, dist, seed)
                        if p.np.isfinite(points).all() and len(p.np.unique(points, axis=0)) == size:
                            break
                        rejected.append(seed)
                        seed += 1000000
                    else:
                        raise ValueError(f'No distinct city positions for {cid}')
                    arrays[cid] = points
                    offset = (2456121200 if smoke else 2456125000) + i*200 + s*80 + d*16 + 2*k
                    cases.append({'id': cid, 'scale': size, 'dist': dist, 'coordinate_seed': seed,
                                  'coordinate_sha256': p.base.fingerprint(points),
                                  'solver_seeds': [offset, offset+1] if partition == 'holdout' else [offset]})
        rng.shuffle(cases)
        maps[partition] = cases
    fresh = {case['coordinate_sha256'] for cases in maps.values() for case in cases}
    assert len(fresh) == len(arrays) == (32 if smoke else 144)
    history = {file.resolve() for file in ROOT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(history - {data.resolve()}):
        with p.np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if (points.ndim >= 2 and points.shape[-1] == 2 and points.shape[-2] in SCALES
                        and points.dtype.kind in 'fiu'):
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, *points.shape[-2:])), file
    p.np.savez_compressed(data, **arrays)
    previous_protocol = comparison.ROOT/'online'/'protocol.json'
    prior = p.read(previous_protocol)
    files = [Path(__file__), data, cross.PLAN, cross.OUT/'summary.json', base.PLAN, base.OUT/'summary.json',
             previous_protocol, Path(comparison.__file__), Path(base.__file__), Path(cross.__file__),
             Path(cross.coords.__code__.co_filename).resolve(), p.search.calibration.previous.DATA]
    plan = {**source, 'files': {**source['files'], **{str(file): p.sha(file) for file in files}},
            'maps': maps, 'scales': list(SCALES), 'rejected_coordinate_seeds': rejected,
            'configs': {**source['configs'], START: start}, 'seed_ids': [START],
            'arms': list(ARMS), 'rounds': 2 if smoke else 12,
            'search_seeds': {rep: 2456121100+i for i, rep in enumerate(repeats)},
            'rerank_per_role': 2, 'mode': 'smoke' if smoke else 'online',
            'model': prior['model'], 'token_budget_per_call': 256, 'temperature': .8,
            'axes': {'amount': [24, 32, 40], 'construction_ants': [8, 12, 16],
                     'repair_profiles': [[1, 128], [1, 256], [2, 128], [2, 256]],
                     'late_action': ['two_opt', 'city', 'city2', 'city23']},
            'numeric_bounds': prior['mutation']['bounds'], 'menu_branches': list(BRANCHES),
            'bootstrap_seed': 2456121050, 'bootstrap_draws': 1000 if smoke else 20000,
            'gates': {'speed_saving': .10, 'quality_gain_pp': .25, 'fast_quality_loss_pp': .25,
                      'hit_loss': .05, 'min_positive_repeats': 3},
            'speed_score': 'Mean of per-scale ratios of actual return means. Count timeouts. No pooled wall times.',
            'quality_score': 'Equal mean of two-second normalized gaps per scale; compare to same-scale reference.',
            'role_guards': 'Speed: fast hit loss <=5 points and returned quality loss <=.25 pp per scale. '
                           'Quality: two-second hit loss <=5 points per scale.',
            'additional_gain': 'A Pareto nomination clears the practical floor vs the frozen strong reference and '
                               'its paired interval beats all valid frozen nominations of the other three arms '
                               'in the same role, including qualifying cross-role nominations. An arm with no '
                               'eligible candidate falls back to the common starting solver. Speed contrasts '
                               'between nominees use the common reference time for normalization.',
            'budget': 'Same candidate-slot allowance and prompt format. Report tokens and exact duplicate reuse.',
            'resume': 'Atomic per-round menus, submitted markers, responses and timing receipts. '
                      'Never reissue an ambiguous paid request.'}
    p.write(path, plan)
    return plan


def menu_for(parent_ids, configs, seen, seed, step, plan):
    rng = random.Random(seed*100 + step)
    known = {p.pilot.identifier(configs[cid]) for cid in set(parent_ids + [START])} | seen
    axes = plan['axes']

    def change(spec, branch):
        if branch == 'repair':
            current = [spec['repair_steps'], spec['pairs_per_repair']]
            spec['repair_steps'], spec['pairs_per_repair'] = rng.choice(
                [pair for pair in axes['repair_profiles'] if pair != current])
        elif branch == 'numeric':
            field = rng.choice(p.pilot.PARAMS)
            low, high = plan['numeric_bounds'][field]
            delta = rng.choice((-1, 1)) if field == 'k' else rng.uniform(-.15, .15)*(high-low)
            spec[field] = round(min(high, max(low, spec[field] + delta)), 6)
        else:
            field = {'width': 'amount', 'ants': 'construction_ants', 'late': 'late_action'}[branch]
            spec[field] = rng.choice([value for value in axes[field] if value != spec[field]])

    proposals = []
    for branch in plan['menu_branches']:
        for draw in range(128):
            parent = rng.choice(sorted(parent_ids))
            spec = dict(configs[parent])
            if branch == 'combined':
                change(spec, rng.choice(('width', 'ants', 'repair')))
                change(spec, 'late')
            else:
                change(spec, branch)
            if draw >= 8:
                change(spec, 'numeric')
            cid = p.pilot.identifier(spec)
            if cid not in known:
                known.add(cid)
                proposals.append({'id': cid, 'spec': spec, 'parent': parent, 'branch': branch})
                break
        else:
            raise RuntimeError(f'No new {branch} variant in round {step}')
    return proposals


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    local = dict(spec)
    action = local.pop('late_action', None)
    if action is None:
        return base.trajectory(points, seed, spec, aco, ref, plan, fixed=fixed)
    plan = {**plan, 'ants': local.pop('construction_ants')}
    local['block_sizes'] = [] if action == 'two_opt' else [2]
    if action in ('two_opt', 'city2') or fixed is not None or local['return_mode'] == 'fast':
        return base.trajectory(points, seed, local, aco, ref, plan, fixed=fixed)

    def blocks(matrix, route, cost, epsilon, _size):
        if action == 'city':
            return None
        updated = cross.previous.prior.relocate_block(matrix, route, cost, epsilon, 2)
        return updated if updated is not None else cross.previous.prior.relocate_block(matrix, route, cost, epsilon, 3)

    engine = SimpleNamespace(prior=base.prior.prior, relocate_block=blocks)
    return p.bind(base.trajectory, prior=engine)(points, seed, local, aco, ref, plan)


def measure(meter, folder, cases, ids, configs, offset):
    expanded = {f'{cid}_{mode}': {**configs[cid], 'return_mode': mode} for cid in ids for mode in MODES}
    names = {f'{cid}_{mode}': (cid, mode) for cid in ids for mode in MODES}
    raw = meter.evaluate(folder, cases, list(expanded), expanded, offset)
    lookup = {c['id']: c for c in cases}
    rows = p.pilot.metric_rows(raw, lookup)
    groups = defaultdict(list)
    for row, item in zip(rows, (r for cid in raw for r in raw[cid])):
        result = item['result']
        assert row['candidate'] == item['identity']['candidate'] and result['returned'] == result['snapshots']['2s']
        row['candidate'], row['mode'] = names[row['candidate']]
        row['scale'] = lookup[row['map']]['scale']
        row['return_seconds'] = result['seconds']
        groups[row['candidate'], row['mode'], row['scale']].append(row)
    assert len(rows) == 2*len(ids)*sum(len(case['solver_seeds']) for case in cases)
    scores = {}
    for cid in ids:
        by_scale = {}
        failures = 0
        for n in SCALES:
            fast, quality = (groups[cid, mode, n] for mode in MODES)
            bad = sum(row['failure'] for row in fast+quality)
            failures += bad
            if not bad:
                by_scale[str(n)] = {'T': float(p.np.mean([row['return_seconds'] for row in fast])),
                                    'H': float(p.np.mean([row['H'] for row in fast])),
                                    'F': float(p.np.mean([row['Q'] for row in fast])),
                                    'Q': float(p.np.mean([row['Q'] for row in quality])),
                                    'long_hit': float(p.np.mean([row['H'] for row in quality]))}
        scores[cid] = {'scales': by_scale, 'failures': failures, 'Q': None, 'T': None, 'F': None, 'H': None}
    origin = scores[START]['scales'] if START in scores else meter.origins[folder]
    assert len(origin) == len(SCALES)
    if START in scores:
        meter.origins[folder] = origin
    for row in scores.values():
        if not row['failures']:
            size_rows = row['scales']
            row.update({key: float(p.np.mean([value[key] for value in size_rows.values()])) for key in ('Q', 'F', 'H')})
            row['T'] = float(p.np.mean([v['T']/origin[n]['T'] for n, v in size_rows.items()]))
    return rows, scores


def eligible(cid, scores, plan, role):
    row = scores[cid]
    if not p.pilot.valid(row):
        return False
    reference, gates = scores[START]['scales'], plan['gates']
    for n, stat in row['scales'].items():
        baseline = reference[n]
        if role == 'speed':
            if stat['H'] < baseline['H'] - gates['hit_loss'] or stat['F'] > baseline['F'] + gates['fast_quality_loss_pp']:
                return False
        elif stat['long_hit'] < baseline['long_hit'] - gates['hit_loss']:
            return False
    return True


def confirmation(meter, frozen, plan, output):
    ids = [START, *sorted(frozen['configs'])]
    cases = plan['maps']['holdout']
    comparison.progress(output, 'holdout', candidates=len(ids), maps=len(cases))
    rows, scores = measure(meter, output/'holdout', cases, ids, {**plan['configs'], **frozen['configs']}, 0)
    p.runner.csv_atomic(output/'holdout_per_seed.csv', rows)
    by_map = defaultdict(list)
    for row in rows:
        by_map[row['candidate'], row['mode'], row['map']].append(row)
    draws, values = {}, {}
    for index, n in enumerate(SCALES):
        group = [case for case in cases if case['scale'] == n]
        draws[n] = p.base.bootstrap(group, {**plan, 'bootstrap_seed': plan['bootstrap_seed']+index})
        for cid in ids:
            if p.pilot.valid(scores[cid]):
                values[cid, n] = {
                    key: p.np.asarray([p.np.mean([row[metric] for row in by_map[cid, mode, case['id']]])
                                     for case in group])
                    for key, mode, metric in (('T', 'fast', 'return_seconds'), ('Q', 'quality', 'Q'))}

    def effect(cid, ref, role):
        observed, samples = [], []
        for n in SCALES:
            a, b = (values[x, n]['T' if role == 'speed' else 'Q'] for x in (cid, ref))
            ix = draws[n]
            if role == 'speed':
                anchor = values[START, n]['T']
                observed.append((b.mean()-a.mean())/anchor.mean())
                samples.append((b[ix].mean(axis=1)-a[ix].mean(axis=1))/anchor[ix].mean(axis=1))
            else:
                difference = b-a
                observed.append(difference.mean())
                samples.append(difference[ix].mean(axis=1))
        return {'estimate': float(p.np.mean(observed)),
                'ci95': p.np.quantile(p.np.mean(samples, axis=0), [.025, .975]).tolist(),
                'per_scale': {str(n): float(delta) for n, delta in zip(SCALES, observed)}}

    results, counts = {}, Counter(dict.fromkeys(ROLES, 0))
    for rep, nominated in frozen['groups'].items():
        results[rep] = {}
        for role in ROLES:
            arms = {}
            for arm in ARMS:
                cid = nominated[arm][role]
                if cid is None or not eligible(cid, scores, plan, role):
                    arms[arm] = {'candidate': cid, 'eligible': False}
                    continue
                controls = {label: sorted({other for other in nominated[label].values()
                                           if other and eligible(other, scores, plan, role)}) or [START]
                            for label in ARMS if label != arm}
                against = {other: effect(cid, other, role)
                           for other in sorted({START, *(x for group in controls.values() for x in group)})}
                result = against[START]
                floor = plan['gates']['speed_saving' if role == 'speed' else 'quality_gain_pp']
                practical = result['estimate'] >= floor and result['ci95'][0] > 0
                extra = practical and all(other['ci95'][0] > 0 for other in against.values())
                arms[arm] = {'candidate': cid, 'eligible': True, 'controls': controls, 'against': against,
                             'practical_vs_start': bool(practical), 'beats_controls': bool(extra)}
            counts[role] += arms['PARETO'].get('beats_controls', False)
            results[rep][role] = arms
    return {'measurements': len(rows), 'scores': scores, 'by_repeat': results, 'positive_pareto_repeats': counts,
            'scale_up_supported': any(n >= plan['gates']['min_positive_repeats'] for n in counts.values())}


def propose(folder, arm, step, parents, menu, configs, scores, plan, key):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'{step:02}_{arm}.json'
    marker = path.with_suffix('.submitted')
    identity = {'parents': parents, 'menu': [item['id'] for item in menu], 'model': plan['model']}
    if path.exists():
        receipt = p.read(path)
        assert receipt['identity'] == identity
        if receipt['status'] in (401, 402, 403, 429):
            raise InterruptedError(f'API HTTP {receipt["status"]} requires review: {path.name}')
        return receipt['selected']
    if marker.exists():
        raise InterruptedError(f'API submission needs reconciliation: {marker.name}')
    if plan['mode'] == 'smoke':
        receipt = {'identity': identity, 'status': 'mock', 'usage': {}, 'selected': (ARMS.index(arm)+step-1)%len(menu)}
    else:
        feedback = [{'spec': configs[cid], 'metrics': scores[cid]} for cid in parents]
        prompt = ('Select a legal TSP heuristic variant from the options. T is the equal-weight return time ratio '
                  'across 200 and 400 cities (lower is better). Q is the two-second route gap (lower is better). '
                  'H is the fast hit rate. Return only JSON, with zero-based integer choice. '
                  + json.dumps({'parents': feedback, 'options': [item['spec'] for item in menu]}))
        body = {'model': plan['model'], 'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': plan['token_budget_per_call'], 'temperature': plan['temperature'],
                'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'}}
        connection = http.client.HTTPSConnection('api.deepseek.com', timeout=180)
        try:
            connection.connect()
            p.write(marker, identity)
            connection.request('POST', '/v1/chat/completions', json.dumps(body),
                               {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
            response = connection.getresponse()
            status = response.status
            try:
                payload = json.loads(response.read())
            except ValueError:
                payload = {}
        finally:
            connection.close()
        selected = None
        if status == 200:
            try:
                choice = json.loads(payload['choices'][0]['message']['content'])['choice']
                if type(choice) is int and 0 <= choice < len(menu):
                    selected = choice
            except (ValueError, TypeError, KeyError, IndexError):
                pass
        receipt = {'identity': identity, 'status': status, 'usage': payload.get('usage', {}), 'selected': selected}
    p.write(path, receipt)
    if receipt['status'] in (401, 402, 403, 429):
        raise InterruptedError(f'API returned HTTP {receipt["status"]}; paid run paused.')
    return receipt['selected']


def verify_solver(meter, plan, output):
    path = output/'solver_acceptance.json'
    if path.exists():
        assert p.read(path)['protocol_sha256'] == p.sha(output/'protocol.json')
        return
    start = plan['configs'][START]
    reference = {'baseline': 1., 'target': 0.}
    first = plan['maps']['pair1']
    results = {}
    for n in SCALES:
        case = next(item for item in first if item['scale'] == n)
        points, seed = meter.archive[case['id']], case['solver_seeds'][0]
        original = base.trajectory(points, seed, plan['configs']['block2_quality'],
                                   meter.aco, reference, plan, fixed=8)
        signature = lambda run: [(x['objective'], x['route_key'], x['pheromone_sha256']) for x in run['trace']]
        assert len(original['trace']) == 8 and not original['algorithm_error']
        results[str(n)] = {}
        for action in plan['axes']['late_action']:
            current = {**start, 'late_action': action, 'return_mode': 'quality'}
            fixed = trajectory(points, seed, current, meter.aco, reference, plan, fixed=8)
            assert not fixed['algorithm_error'] and signature(fixed) == signature(original)
            assert fixed['routes'] == original['routes']
            actual = trajectory(points, seed, current, meter.aco, reference, plan)
            assert not actual['algorithm_error'] and actual['refinement']
            assert actual['returned'] == actual['snapshots']['2s']
            results[str(n)][action] = len(actual['refinement']['scans'])
    p.write(path, {'protocol_sha256': p.sha(output/'protocol.json'), 'identical_fixed_iterations': 8,
                  'late_refinement_scans': results, 'api_calls': 0})
    print('Solver acceptance passed at both scales.', flush=True)


def execute(output, plan, key):
    proto = output/'protocol.json'
    stop = p.bind(p.stop, OUT=output)
    p.search.OUT, p.search.PLAN = output, proto
    p.segmented.POLICY = proto
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    if plan['mode'] == 'online':
        receipt = p.read(ROOT/'acceptance'/'summary.json')
        assert p.read(ROOT/'acceptance'/'state.json')['status'] == 'completed'
        assert receipt['protocol_sha256'] == p.sha(ROOT/'acceptance'/'protocol.json')
        p.base.timing.verify(p.read(ROOT/'acceptance'/'protocol.json'))
        if not key:
            raise InterruptedError('DeepSeek credentials unavailable')
    fused.move_class = fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}

    class Measurements(fused.Measurements):
        timed_block = p.bind(p.pilot.Measurements.block, trajectory=trajectory, stopped=stop)

    rank = p.bind(comparison.ranked, eligible=eligible)
    parents = p.bind(comparison.parents, eligible=eligible, ranked=rank)
    run_pair = p.bind(comparison.run_pair, old=SimpleNamespace(metrics=measure), menu_for=menu_for,
                      parents=parents, ranked=rank)
    frozen = {'protocol_sha256': p.sha(proto), 'groups': {}, 'configs': {}, 'development_hashes': {}}
    counts = Counter()
    with p.np.load(output/'cases.npz', allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        meter.origins = {}
        if plan['mode'] == 'smoke':
            verify_solver(meter, plan, output)

        def response(*args):
            return propose(*args, key)

        for rep in plan['search_seeds']:
            path = output/rep/'development.json'
            if not path.exists():
                p.write(path, run_pair(meter, rep, plan, output, response, stop))
            result = p.read(path)
            counts.update({key: result[key] for key in ('search_measurements', 'rerank_measurements')})
            frozen['groups'][rep] = result['nominations']
            frozen['development_hashes'][rep] = p.sha(path)
            for group in result['nominations'].values():
                for cid in group.values():
                    if cid is not None:
                        assert frozen['configs'].setdefault(cid, result['configs'][cid]) == result['configs'][cid]
        path = output/'frozen_finalists.json'
        if path.exists():
            assert p.read(path) == frozen
        else:
            p.write(path, frozen)
        receipts = {arm: [p.read(file) for file in output.glob(f'pair*/responses/*_{arm}.json')] for arm in ARMS}
        assert all(len(items) == len(plan['search_seeds'])*plan['rounds'] for items in receipts.values())
        result = confirmation(meter, frozen, plan, output)
    usage = {arm: Counter() for arm in ARMS}
    for arm, items in receipts.items():
        for item in items:
            usage[arm].update({k: v for k, v in item['usage'].items() if type(v) is int})
    p.write(output/'summary.json', {**result, **counts, 'protocol_sha256': p.sha(proto),
            'frozen_sha256': p.sha(path), 'api_calls': 0 if plan['mode'] == 'smoke' else sum(map(len, receipts.values())),
            'slots_by_arm': {arm: len(items) for arm, items in receipts.items()}, 'api_usage_by_arm': usage,
            'invalid_by_arm': {arm: sum(row['selected'] is None for row in items) for arm, items in receipts.items()}})
    comparison.progress(output, 'holdout', status='completed', measurements=result['measurements'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--key-stdin', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    key = sys.stdin.readline().strip() if args.key_stdin else os.environ.get('DEEPSEEK_API_KEY', '')
    output = ROOT/('acceptance' if args.smoke else 'online')
    output.mkdir(parents=True, exist_ok=True)
    state = output/'state.json'
    with (output/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            if state.exists() and p.read(state)['status'] == 'completed':
                return
            comparison.progress(output, 'preparation')
            execute(output, prepare(output, args.smoke), key)
        except InterruptedError as exc:
            comparison.progress(output, 'interrupted', status='paused', reason=str(exc))
            print(f'Paused: {exc}', flush=True)
        except Exception as exc:
            comparison.progress(output, 'interrupted', status='error', reason=repr(exc))
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
