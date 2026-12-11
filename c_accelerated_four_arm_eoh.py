"""Compare four equal-call search policies on a common accelerated TSP400 solver."""

import argparse
from collections import Counter
import msvcrt
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_accelerated_reference_panel as panel
import c_four_arm_endpoint_eoh as old

fused, p = panel.fused, panel.p
ROOT = panel.OUT.with_name('20261209_统一加速实现_四组等预算EoH')
ARMS = old.ARMS
ROLES = ('quality', 'speed')
OBJECTIVES = {'quality': 'Q', 'speed': 'T'}
MENU = ('numeric', 'width', 'repair', 'refine', 'repair', 'numeric')
ACCELERATION = {'fused_near': True, 'fallback_mode': 'fallback_combined'}


def prepare(output, smoke):
    path, data = output / 'protocol.json', output / 'cases.npz'
    if path.exists():
        plan = p.read(path)
        p.base.timing.verify(plan)
        return plan
    source = p.read(panel.PLAN)
    p.base.timing.verify(source)
    frozen_path = panel.OUT / 'frozen_references.json'
    frozen = p.read(frozen_path)
    assert frozen['source_protocol_sha256'] == p.sha(panel.PLAN)
    assert frozen['source_summary_sha256'] == p.sha(panel.OUT / 'summary.json')
    assert p.read(panel.STATE)['status'] == 'completed'
    starts = frozen['common_seed_pool']
    assert len(set(starts)) == 3 and all(frozen[role] in starts for role in ROLES)
    assert all(frozen['configs'][cid] == source['configs'][cid] for cid in starts)
    reps = ['pair1'] if smoke else [f'pair{i}' for i in range(1, 5)]
    partitions = {**dict.fromkeys(reps, 1), **{rep + '_rerank': 2 for rep in reps},
                  'holdout': 1 if smoke else 6}
    maps = p.base.timing.datasets(data, partitions, 11226121000 if smoke else 11326120900)
    with p.np.load(data, allow_pickle=False) as archive:
        hashes = {cid: p.base.fingerprint(archive[cid]) for cid in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == (16 if smoke else 72)
    history = {item.resolve() for item in ROOT.parent.rglob('*.npz')}
    history.update(item.resolve() for item in (p.runner.HERE / 'runs').rglob('*.npz'))
    for item in sorted(history - {data.resolve()}):
        with p.np.load(item, allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    points = archive[cid]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), item
    shuffle = random.Random(2296120901)
    for i, (stage, cases) in enumerate(maps.items()):
        assert Counter(case['dist'] for case in cases) == dict.fromkeys(p.base.DIST, partitions[stage])
        shuffle.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2296121200 + 100*i + 2*j + k + (0 if smoke else 2000)
                                    for k in range(2 if stage == 'holdout' else 1)]
    prior_plan = old.ROOT / 'online' / 'protocol.json'
    mutation = p.read(prior_plan)['mutation']
    mutation = {key: mutation[key] for key in ('bounds', 'widths', 'local_continuous_fraction',
                                               'max_draws_per_round', 'refine_at')}
    cal_data = p.search.calibration.previous.DATA
    locked = [Path(__file__), data, panel.PLAN, panel.OUT / 'summary.json', frozen_path,
              prior_plan, cal_data, fused.SOURCE, fused.DLL, Path(old.__file__),
              Path(old.online.__file__), Path(p.pilot.__file__), Path(p.segmented.__file__),
              Path(p.pilot.selectors.__file__)]
    plan = {**source, 'files': {**source['files'], **{str(item): p.sha(item) for item in locked}},
            'maps': maps, 'seed_ids': starts, 'role_refs': {role: frozen[role] for role in ROLES},
            'arms': list(ARMS), 'search_seeds': {rep: 2296120900+i for i, rep in enumerate(reps)},
            'rounds': 2 if smoke else 16, 'rerank_per_role': 2,
            'mutation': mutation, 'repair_profiles': [[0, 256], [1, 128], [1, 256], [2, 128], [2, 256]],
            'menu_branches': list(MENU), 'mode': 'smoke' if smoke else 'online',
            'model': p.read(prior_plan)['model'], 'token_budget_per_call': 256,
            'gates': {'quality_gain_pp': .25, 'speed_saving': .10, 'speed_quality_loss_pp': .25,
                      'hit_loss': .05, 'min_positive_repeats_for_scale_up': 3},
            'bootstrap_seed': 2296120912, 'bootstrap_draws': 1000 if smoke else 20000,
            'policy': {'GEN': 'fixed parent pool', 'QUALITY': 'rank by Q', 'SPEED': 'rank by T',
                       'PARETO': 'archive selection in Q and T'},
            'feedback': 'Same prompt and measured fields, including candidate Q, T and H.',
            'rerank': 'Shortlist up to two per role using 4 maps, rerank using 8 disjoint maps.',
            'failed_slot_policy': 'Invalid completed reply consumes one slot. Never repeat uncertain submission.',
            'shared_implementation': ACCELERATION}
    p.write(path, plan)
    return plan


def menu_for(parent_ids, configs, seen, seed, step, plan):
    rules = plan['mutation']
    rng = random.Random(seed*100 + step)
    order = sorted(parent_ids)
    menu = []
    for branch in plan['menu_branches']:
        for _ in range(rules['max_draws_per_round']):
            parent = rng.choice(order)
            original = configs[parent]
            spec = dict(original)
            if branch == 'numeric':
                field = rng.choice(p.pilot.PARAMS)
                low, high = rules['bounds'][field]
                radius = (high - low) * rules['local_continuous_fraction']
                delta = rng.choice((-1, 1)) if field == 'k' else rng.uniform(-radius, radius)
                spec[field] = round(min(high, max(low, spec[field] + delta)), 6)
            elif branch == 'width':
                spec['amount'] = rng.choice([w for w in rules['widths'] if w != spec['amount']])
            elif branch == 'repair':
                current = [spec['repair_steps'], spec['pairs_per_repair']]
                spec['repair_steps'], spec['pairs_per_repair'] = rng.choice(
                    [pair for pair in plan['repair_profiles'] if pair != current])
            elif 'refine_at' in spec:
                del spec['refine_at']
            else:
                spec['refine_at'] = rules['refine_at']
            # Toggle/structural branches can be exhausted after seeing equivalent children.
            # Add a local parameter change on later draws so every slot gets a fresh option.
            if branch != 'numeric' and _ >= len(order)*3:
                low, high = rules['bounds']['mix']
                radius = (high - low) * rules['local_continuous_fraction']
                spec['mix'] = round(min(high, max(low, spec['mix'] + rng.uniform(-radius, radius))), 6)
            cid = p.pilot.identifier(spec)
            if cid not in seen and all(item['id'] != cid for item in menu):
                assert spec != original and all(spec[k] == v for k, v in ACCELERATION.items())
                menu.append({'id': cid, 'spec': spec, 'branch': branch, 'parent': parent})
                break
        else:
            raise RuntimeError(f'No unique {branch} proposal for round {step}')
    return menu


def eligible(cid, scores, plan, role):
    row, ref = scores[cid], scores[plan['role_refs'][role]]
    if not p.pilot.valid(row) or row['H'] < ref['H'] - plan['gates']['hit_loss']:
        return False
    return role == 'quality' or row['Q'] <= ref['Q'] + plan['gates']['speed_quality_loss_pp']


def ranked(ids, scores, plan, role):
    keys = ('Q', 'T') if role == 'quality' else ('T', 'Q')
    return sorted((cid for cid in ids if eligible(cid, scores, plan, role)),
                  key=lambda cid: (scores[cid][keys[0]], scores[cid][keys[1]], cid))


def parents(arm, history, scores, plan):
    starts = plan['seed_ids']
    if arm == 'GEN' or not history:
        return starts
    pool = starts + history
    if arm == 'PARETO':
        valid = [cid for cid in pool if eligible(cid, scores, plan, 'quality')]
        return p.pilot.choose('PARETO', valid, scores)
    return ranked(pool, scores, plan, arm.lower())[:2]


def progress(output, stage, **fields):
    calls = list(output.glob('pair*/responses/*.json'))
    pending = list(output.glob('pair*/responses/*.submitted'))
    unresolved = [str(path.relative_to(output)) for path in pending if not path.with_suffix('.json').exists()]
    p.write(output / 'state.json', {'status': 'running', 'stage': stage,
                                   'api_calls': 0 if output.name == 'acceptance' else len(calls),
                                   'unresolved_submissions': unresolved, **fields})


def run_pair(meter, rep, plan, output, propose, stop):
    folder = output / rep
    (folder / 'proposals').mkdir(parents=True, exist_ok=True)
    cases = plan['maps'][rep]
    starts = plan['seed_ids']
    configs = dict(plan['configs'])
    progress(output, 'search', rep=rep, round=0, rounds=plan['rounds'])
    rows, scores = old.metrics(meter, folder, cases, starts, configs, 0)
    assert all(p.pilot.valid(scores[cid]) for cid in starts)
    histories = {arm: [] for arm in ARMS}
    ledger = []
    for step in range(1, plan['rounds'] + 1):
        shift = (step + int(rep[-1])) % len(ARMS)
        selected = {}
        for arm in ARMS[shift:] + ARMS[:shift]:
            stop()
            history = histories[arm]
            pool = parents(arm, history, scores, plan)
            menu = menu_for(pool, configs, set(starts + history), plan['search_seeds'][rep], step, plan)
            p.write(folder / 'proposals' / f'{step:02}_{arm}.json', {'parents': pool, 'menu': menu})
            choice = propose(folder / 'responses', arm, step, pool, menu, configs, scores, plan)
            selected[arm] = None
            if choice is not None:
                item = menu[choice]
                cid = item['id']
                assert configs.setdefault(cid, item['spec']) == item['spec'] and cid not in history
                history.append(cid)
                selected[arm] = item
        new = list(dict.fromkeys(item['id'] for item in selected.values() if item and item['id'] not in scores))
        if new:
            extra, measured = old.metrics(meter, folder, cases, new, configs, step)
            rows.extend(extra)
            scores.update(measured)
        ledger.append(selected)
        progress(output, 'search', rep=rep, round=step, rounds=plan['rounds'])
        print(f'{rep}: search {step}/{plan["rounds"]}, {len(new)} new measured configurations.', flush=True)
    p.runner.csv_atomic(folder / 'search_per_seed.csv', rows)
    shortlist = {arm: {role: ranked(histories[arm], scores, plan, role)[:plan['rerank_per_role']]
                       for role in ROLES} for arm in ARMS}
    ids = list(dict.fromkeys([*starts, *(cid for arm in ARMS for role in ROLES for cid in shortlist[arm][role])]))
    progress(output, 'rerank', rep=rep, candidates=len(ids))
    rerank_rows, rerank_scores = old.metrics(meter, folder/'rerank', plan['maps'][rep + '_rerank'], ids, configs, 0)
    assert all(p.pilot.valid(rerank_scores[cid]) for cid in starts)
    p.runner.csv_atomic(folder / 'rerank_per_seed.csv', rerank_rows)
    nominees = {arm: {role: next(iter(ranked(shortlist[arm][role], rerank_scores, plan, role)), None)
                      for role in ROLES} for arm in ARMS}
    return {'ledger': ledger, 'search_scores': scores, 'shortlist': shortlist, 'rerank_scores': rerank_scores,
            'nominations': nominees, 'configs': {cid: configs[cid] for cid in scores},
            'search_measurements': len(rows), 'rerank_measurements': len(rerank_rows)}


def confirm(meter, frozen, plan, output):
    refs = plan['role_refs']
    ids = list(dict.fromkeys([*plan['seed_ids'], *sorted(frozen['configs'])]))
    cases = plan['maps']['holdout']
    progress(output, 'holdout', candidates=len(ids), maps=len(cases))
    rows, scores = old.metrics(meter, output / 'holdout', cases, ids, {**plan['configs'], **frozen['configs']}, 0)
    assert len(rows) == len(ids) * sum(len(case['solver_seeds']) for case in cases)
    assert all(p.pilot.valid(scores[cid]) for cid in plan['seed_ids'])
    p.runner.csv_atomic(output / 'holdout_per_seed.csv', rows)
    draws = p.base.bootstrap(cases, plan)
    values = {cid: {key: p.np.asarray([p.np.mean([row[key] for row in rows
                       if row['candidate'] == cid and row['map'] == case['id']]) for case in cases])
                    for key in OBJECTIVES.values()} for cid in ids if p.pilot.valid(scores[cid])}
    results, repeats = {}, {role: 0 for role in ROLES}
    for rep, teams in frozen['groups'].items():
        results[rep] = {}
        for role, key in OBJECTIVES.items():
            ref = refs[role]
            output_by_arm = {}
            for arm in ARMS:
                cid = teams[arm][role]
                if cid is None or not eligible(cid, scores, plan, role):
                    output_by_arm[arm] = {'candidate': cid, 'eligible': False}
                    continue
                benchmarks = {label: sorted({c for c in teams[label].values()
                                              if c and eligible(c, scores, plan, role)})
                              for label in ARMS if label != arm}
                compared = sorted({ref, *(c for group in benchmarks.values() for c in group)})
                vals = values[cid][key]
                stats = {c: (p.runner.stats(values[c][key] - vals, draws) if role == 'quality'
                             else p.runner.stats(vals, draws, values[c][key])) for c in compared}
                wins = {c: (entry['ci95'][0] > 0 if role == 'quality' else entry['ci95'][1] < 1)
                        for c, entry in stats.items()}
                effect = stats[ref]['estimate'] if role == 'quality' else 1 - stats[ref]['estimate']
                threshold = plan['gates']['quality_gain_pp' if role == 'quality' else 'speed_saving']
                practical = bool(effect >= threshold and wins[ref])
                beats_controls = bool(practical and all(
                    wins[c] for group in benchmarks.values() for c in group))
                output_by_arm[arm] = {'candidate': cid, 'eligible': True, 'effect_vs_fixed': effect,
                                      'practical_vs_fixed': practical, 'beats_controls': beats_controls,
                                      'benchmarks': benchmarks, 'against': stats,
                                      'quality_delta_pp': scores[cid]['Q'] - scores[ref]['Q'],
                                      'hit_delta': scores[cid]['H'] - scores[ref]['H']}
            repeats[role] += output_by_arm['PARETO'].get('beats_controls', False)
            results[rep][role] = output_by_arm
    return {'measurements': len(rows), 'scores': scores, 'by_repeat': results,
            'positive_pareto_repeats': repeats,
            'scale_up_supported': any(v >= plan['gates']['min_positive_repeats_for_scale_up']
                                      for v in repeats.values())}


def verify_kernel(meter, plan):
    case = plan['maps']['pair1'][0]
    points = meter.archive[case['id']]
    seed = case['solver_seeds'][0]
    refs = {'baseline': 1., 'target': 0.}
    configs = plan['configs']
    starts = plan['seed_ids']
    proposal = menu_for(starts, configs, set(starts), plan['search_seeds']['pair1'], 1, plan)
    assert proposal == menu_for(starts, configs, set(starts), plan['search_seeds']['pair1'], 1, plan)
    checks = {cid: configs[cid] for cid in starts}
    checks.update({item['id']: item['spec'] for item in proposal})
    zero_repair = {**configs[starts[0]], 'repair_steps': 0, 'pairs_per_repair': 256}
    checks[p.pilot.identifier(zero_repair)] = zero_repair
    for spec in checks.values():
        assert all(spec[k] == v for k, v in ACCELERATION.items())
        fast = fused.trajectory(points, seed, spec, meter.aco, refs, plan, fixed=4)
        slow = fused.trajectory(points, seed, {**spec, 'fused_near': False}, meter.aco, refs, plan, fixed=4)
        signature = lambda r: [(x['objective'], x['route_key'], x['pheromone_sha256']) for x in r['trace']]
        assert not fast['algorithm_error'] and len(fast['trace']) == 4
        assert signature(fast) == signature(slow) and fast['routes'] == slow['routes']
        assert fast['total_moves'] == 4 * plan['ants'] * 399
    return {'exact_parity_configurations': len(checks), 'iterations': 4}


def execute(output, plan, smoke):
    proto = output / 'protocol.json'
    stop = p.bind(p.stop, OUT=output)
    p.search.OUT, p.search.PLAN = output, proto
    p.segmented.POLICY = proto
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    fused.move_class = fused.fused_moves()
    if not smoke:
        verified = p.read(ROOT / 'acceptance' / 'summary.json')
        assert p.read(ROOT / 'acceptance' / 'state.json')['status'] == 'completed'
        assert verified['protocol_sha256'] == p.sha(ROOT / 'acceptance' / 'protocol.json')
        p.base.timing.verify(p.read(ROOT / 'acceptance' / 'protocol.json'))
        if not old.online.engine.KEY:
            raise InterruptedError('DEEPSEEK_API_KEY is not configured for this process')

    class Measurements(fused.Measurements):
        timed_block = p.bind(p.pilot.Measurements.block, trajectory=fused.trajectory, stopped=stop)

    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    propose = p.bind(old.propose, SMOKE=smoke)
    began = time.perf_counter()
    with p.np.load(output / 'cases.npz', allow_pickle=False) as archive:
        meter = Measurements(archive, plan, solve, aco, models)
        checks = verify_kernel(meter, plan) if smoke else None
        frozen = {'protocol_sha256': p.sha(proto), 'groups': {}, 'configs': {}, 'development_hashes': {}}
        costs = Counter()
        for rep in plan['search_seeds']:
            path = output / rep / 'development.json'
            if not path.exists():
                p.write(path, run_pair(meter, rep, plan, output, propose, stop))
            result = p.read(path)
            costs.update({key: result[key] for key in ('search_measurements', 'rerank_measurements')})
            frozen['groups'][rep] = result['nominations']
            frozen['development_hashes'][rep] = p.sha(path)
            for nominees in result['nominations'].values():
                for cid in nominees.values():
                    if cid is not None:
                        assert frozen['configs'].setdefault(cid, result['configs'][cid]) == result['configs'][cid]
        freeze = output / 'frozen_finalists.json'
        if freeze.exists():
            assert p.read(freeze) == frozen
        else:
            p.write(freeze, frozen)
        replies = {arm: [p.read(path) for path in output.glob(f'pair*/responses/*_{arm}.json')] for arm in ARMS}
        assert all(len(rows) == len(plan['search_seeds'])*plan['rounds'] for rows in replies.values())
        tokens = {arm: Counter() for arm in ARMS}
        for arm, rows in replies.items():
            for row in rows:
                tokens[arm].update({key: value for key, value in row['usage'].items() if type(value) is int})
        summary = confirm(meter, frozen, plan, output)
    calls = 0 if smoke else sum(map(len, replies.values()))
    p.write(output / 'summary.json', {**summary, **costs, 'api_calls': calls, 'api_usage_by_arm': tokens,
                                    'slots_by_arm': {arm: len(rows) for arm, rows in replies.items()},
                                    'invalid_replies_by_arm': {arm: sum(x['selected'] is None for x in rows)
                                                               for arm, rows in replies.items()},
                                    'acceptance_checks': checks, 'session_seconds': time.perf_counter() - began,
                                    'protocol_sha256': p.sha(proto), 'frozen_sha256': p.sha(freeze)})
    progress(output, 'holdout', status='completed', measurements=summary['measurements'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--key-stdin', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.key_stdin:
        old.online.engine.KEY = sys.stdin.readline().strip()
    output = ROOT / ('acceptance' if args.smoke else 'online')
    output.mkdir(parents=True, exist_ok=True)
    state = output / 'state.json'
    with (output / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            if state.exists() and p.read(state)['status'] == 'completed':
                return
            progress(output, 'preparation')
            execute(output, prepare(output, args.smoke), args.smoke)
        except InterruptedError as exc:
            p.write(state, {**p.read(state), 'status': 'paused', 'reason': str(exc)})
            print(f'Paused: {exc}', flush=True)
        except Exception as exc:
            p.write(state, {**p.read(state), 'status': 'error', 'reason': str(exc)})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
