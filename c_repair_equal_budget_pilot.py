"""Paired adaptive zero-API search and conditional independent validation."""

import argparse
from collections import Counter
import json
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_repair_construction_confirmation as source
from final_archive import Evaluation, freeze
import numpy as np
import prepare_objective_comparison as selectors
import torch

base, runner, frozen = source.base, source.runner, source.frozen
read, write, sha = source.read, source.write, source.sha
save_block, load_block = source.save_block, source.load_block
OUT = source.OUT.parent / '20261204_两次换边起点零API等预算预试'
PLAN, DATA = OUT / 'protocol.json', OUT / 'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_两次换边起点零API等预算搜索预试_20261204.txt')
C, START = source.C, source.Q
ARMS = ('SO', 'PARETO')
REPETITIONS = tuple(f'pair{i}' for i in range(1, 5))
GENES = ('mix', 'rank_power', 'density_power', 'k', 'near', 'neighbors', 'far_multiplier',
         'repair_steps', 'pairs_per_repair')
DISCRETE = {'near': [False, True], 'neighbors': [8, 12, 16], 'far_multiplier': [.25, .5, .75],
            'repair_steps': [1, 2], 'pairs_per_repair': [128, 256]}
PARAMS = GENES[:4]


def normalize(spec, rules):
    fields = {k: spec[k] for k in PARAMS}
    material = {**fields, 'style': 'adaptive_distance', 'rank_blend': 0., 'far_floor': 0.}
    parsed, _ = selectors.validate_proposal(json.dumps(material))
    result = {k: parsed[k] for k in PARAMS}
    for key, choices in rules['discrete'].items():
        assert spec[key] in choices
        result[key] = spec[key]
    if not result['near']:
        result.update(neighbors=12, far_multiplier=.5)
    return result


def identifier(spec):
    return runner.digest_object(spec)


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old = read(source.PLAN)
    base.timing.verify(old)
    assert read(source.OUT / 'state.json')['status'] == 'completed'
    assert read(source.OUT / 'confirmation_decision.json')['double_two_metric_reference']
    assert old['arms'][START] == {'near': True, 'far_multiplier': .5, 'repair_steps': 2}
    part = {**dict.fromkeys(REPETITIONS, 1), 'holdout': 3, 'smoke': 1}
    maps = base.timing.datasets(DATA, part, 8326120400)
    with np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(hashes) == len(fresh) == 32
    history = set(Path(p).resolve() for p in old['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve() != DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE / 'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    arr = archive[key]
                except ValueError:
                    continue
                if arr.shape[-2:] == (400, 2) and arr.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(points) in fresh for points in arr.reshape(-1, 400, 2)), path
    rng = random.Random(1926120401)
    for i, batch in enumerate(maps.values()):
        rng.shuffle(batch)
        for j, case in enumerate(batch):
            case['coordinate_seed'] = case.pop('seed')+3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [1926120500+100*i+2*j+k for k in range(2)]
    mutation = {'bounds': selectors.tuning.BOUNDS, 'discrete': DISCRETE, 'global_probability': .30,
                'local_change_counts': [1, 2, 2, 3], 'local_continuous_fraction': .15,
                'max_draws_per_round': 128, 'genes': list(GENES)}
    params = read(Path(old['references'][base.REFERENCE]))
    start = normalize({**params, **old['arms'][START], 'neighbors': old['neighbors'],
                       'pairs_per_repair': old['pairs_per_repair']}, mutation)
    c = {**start, 'repair_steps': 1}
    assert old['arms'][C] == {'near': True, 'far_multiplier': .5, 'repair_steps': 1}
    controls = {C: identifier(c), START: identifier(start)}
    locked = [Path(__file__), DESIGN, DATA, source.PLAN, source.OUT / 'confirmation_decision.json',
              Path(selectors.__file__)]
    plan = {k: old[k] for k in ('ants', 'directed_neighbors', 'accept_epsilon', 'deadlines',
                               'baseline_iterations', 'target_iterations', 'target_seed_offset', 'cpu_limit',
                               'attempt_limit', 'references')}
    plan.update(files={**old['files'], **{str(p): sha(p) for p in locked}}, maps=maps,
                deduplicated_against=list(map(str, sorted(history))), controls=controls,
                configs={identifier(c): c, identifier(start): start}, mutation=mutation,
                search_seeds=dict(zip(REPETITIONS, range(1926120601, 1926120605))),
                evaluations_per_arm=12, bootstrap_seed=1926120612, bootstrap_draws=20000,
                dev_thresholds={'quality_pp': .125, 'speed_saving': .05},
                confirm_thresholds={'quality_pp': .25, 'speed_saving': .10},
                max_time_loss=.10, max_quality_loss_pp=.25, max_final_loss_pp=.25, max_hit_loss=.05,
                divergence_gate=3, torch_threads=1, python=sys.version, torch=str(torch.__version__),
                numpy=np.__version__, api_calls=0)
    write(PLAN, plan)
    return plan


def stopped():
    if (OUT / 'STOP').exists():
        raise InterruptedError('stop_requested')
    if base.monitor.dd2_running():
        raise InterruptedError('DD2')


def mutate(parents, seen, seed, generation, plan):
    rules = plan['mutation']
    rng = random.Random(seed*100+generation)
    ordered = sorted(parents)
    for attempt in range(1, rules['max_draws_per_round']+1):
        pid = rng.choice(ordered)
        spec = dict(parents[pid])
        global_draw = rng.random() < rules['global_probability']
        changed = rules['genes'] if global_draw else rng.sample(
            rules['genes'], rng.choice(rules['local_change_counts']))
        for k in changed:
            if k in rules['discrete']:
                spec[k] = rng.choice(rules['discrete'][k])
                continue
            low, high = rules['bounds'][k]
            if k == 'k':
                spec[k] = rng.randint(low, high) if global_draw else min(high, max(low, spec[k]+rng.choice((-1, 1))))
            else:
                step = (high-low)*rules['local_continuous_fraction']
                spec[k] = rng.uniform(low, high) if global_draw else min(high, max(low, spec[k]+rng.uniform(-step, step)))
        spec = normalize(spec, rules)
        cid = identifier(spec)
        if cid not in seen:
            return {'id': cid, 'spec': spec, 'mutated_parent': pid, 'draws': attempt}
    raise ValueError(f'Could not find a new candidate in round {generation}')


def trajectory(points, seed, spec, aco, ref, plan, fixed=None):
    parameters = {**{k: spec[k] for k in PARAMS}, 'style': 'adaptive_distance',
                  'rank_blend': 0., 'far_floor': 0.}
    engine = base.previous.engine
    return frozen.trajectory(points, seed, lambda d: engine.score(parameters, d), aco, 'candidate', ref,
        {**plan, 'neighbors': spec['neighbors'], 'pairs_per_repair': spec['pairs_per_repair'],
         'arms': {'candidate': {k: spec[k] for k in ('near', 'far_multiplier', 'repair_steps')}}}, fixed=fixed)


class Measurements:
    def __init__(self, archive, plan, solve, aco, models):
        self.archive, self.plan, self.solve, self.aco, self.models = archive, plan, solve, aco, models
        self.protocol_hash = sha(PLAN)

    def reference(self, folder, case, seed):
        points = self.archive[case['id']]
        assert base.fingerprint(points) == case['coordinate_sha256']
        tag = frozen.frozen.identity(case, seed, self.protocol_hash)
        path = folder / 'references' / frozen.frozen.block_path(case, seed)
        if path.exists():
            ref = load_block(path, tag)
        else:
            stopped()
            baseline = self.solve(points, seed, self.models['B0'], self.aco,
                                  max_iterations=self.plan['baseline_iterations'])
            goal = self.solve(points, seed+self.plan['target_seed_offset'], self.models['SO_05'], self.aco,
                              max_iterations=self.plan['target_iterations'])
            ref = {'identity': tag, 'baseline': baseline['trace'][-1]['objective'],
                   'target': goal['trace'][-1]['objective']}
            assert all(math.isfinite(ref[k]) and ref[k] > 0 for k in ('baseline', 'target'))
            save_block(path, ref)
        return ref, {**tag, 'reference_sha256': sha(path)}

    def block(self, folder, case, seed, order, configs):
        ref, tag = self.reference(folder, case, seed)
        points = self.archive[case['id']]
        base_path = frozen.frozen.block_path(case, seed)
        cache, missing = {}, []
        for cid in order:
            path = folder / 'raw' / f'{Path(base_path).stem}_{cid}.json'
            ident = {**tag, 'candidate': cid}
            if path.exists():
                cache[cid] = load_block(path, ident)
            else:
                missing.append((cid, path, ident))
        if not missing:
            return cache
        stem = f'{Path(base_path).stem}_{runner.digest_object(order)}'
        for attempt in range(self.plan['attempt_limit']):
            stopped()
            path = folder / 'attempts' / f'{stem}_{attempt:02}.json'
            a_tag = {**tag, 'candidates': order}
            if path.exists():
                saved = load_block(path, a_tag)
                if saved['reason'] is not None:
                    continue
                records = saved['records']
            else:
                records = {}
                save_block(path, {'identity': a_tag, 'records': records, 'reason': 'incomplete'})
                cause = None
                for cid, _, ident in missing:
                    stopped()
                    start = base.monitor.ticks()
                    actual = trajectory(points, seed, configs[cid], self.aco, ref, self.plan)
                    end = base.monitor.ticks()
                    stopped()
                    busy = 1-(end[0]-start[0])/max(1,end[1]-start[1])
                    records[cid] = {'identity': ident, 'reference': ref, 'result': {**actual, 'cpu_busy': busy}}
                    if busy > self.plan['cpu_limit']:
                        cause = 'system_cpu'
                        break
                save_block(path, {'identity': a_tag, 'records': records, 'reason': cause})
                if cause:
                    print(f'CPU retry: {folder.name} {case["id"]} seed={seed} attempt={attempt+1}', flush=True)
                    time.sleep(2)
                    continue
            for cid, dest, _ in missing:
                save_block(dest, records[cid])
                cache[cid] = records[cid]
            return cache
        raise RuntimeError(f'CPU retry budget exhausted: {base_path}')

    def evaluate(self, folder, cases, ids, configs, offset):
        for d in ('raw', 'attempts', 'references'):
            (folder / d).mkdir(parents=True, exist_ok=True)
        result = {cid: [] for cid in ids}
        for i, case in enumerate(cases):
            stopped()
            for j, seed in enumerate(case['solver_seeds']):
                shift = (2*i+j+offset) % len(ids)
                order = ids[shift:]+ids[:shift]
                for cid, row in self.block(folder, case, seed, order, configs).items():
                    result[cid].append(row)
        return result


def validate(archive, plan, aco, models):
    folder = OUT / 'acceptance'
    folder.mkdir(exist_ok=True)
    path = folder / 'verified.json'
    if path.exists():
        assert read(path)['protocol_sha256'] == sha(PLAN)
        return
    smoke = plan['maps']['smoke'][0]
    points = archive[smoke['id']]
    seed = smoke['solver_seeds'][0]
    ref = {'baseline': 1, 'target': 0}
    for name, cid in plan['controls'].items():
        actual = trajectory(points, seed, plan['configs'][cid], aco, ref, plan, fixed=48)
        baseline = frozen.trajectory(points, seed, models[base.REFERENCE], aco, name, ref,
            {**plan, 'neighbors': 12, 'pairs_per_repair': 256, 'arms': {
                name: {'near': True, 'far_multiplier': .5, 'repair_steps': 2 if name == START else 1}}}, fixed=48)
        assert not actual['algorithm_error'] and len(actual['trace']) == 48
        def native(r):
            return [(s['objective'], r['routes'][s['route_key']], s['pheromone_sha256']) for s in r['trace']]
        assert native(actual) == native(baseline) and actual['routes'] == baseline['routes']
        frozen.verify_repairs(actual, plan['configs'][cid]['repair_steps'], dict(plan, pairs_per_repair=256), timed=False)
    start = plan['controls'][START]
    initial = {start: plan['configs'][start]}
    assert mutate(initial, set(plan['configs']), plan['search_seeds'][REPETITIONS[0]], 1, plan) == mutate(
        initial, set(plan['configs']), plan['search_seeds'][REPETITIONS[0]], 1, plan)
    write(path, {'protocol_sha256': sha(PLAN), 'fixed_iterations': 48, 'both_controls_identical': True,
                 'shared_mutation_reproducible': True})
    print('Acceptance complete: frozen controls and shared mutation verified.', flush=True)


def metric_rows(records, case_lookup):
    rows = []
    for cid, group in records.items():
        for row in group:
            tag, r = row['identity'], row['result']
            ref = row['reference']
            scored = frozen.prior.score_events(r['events'], r['trace'], ref)
            assert all(r[k] == scored[k] for k in scored)
            assert case_lookup[tag['map']]['coordinate_sha256'] == tag['coordinate_sha256']
            rows.append({'candidate': cid, 'map': tag['map'], 'dist': tag['dist'], 'seed': tag['seed'],
                         'Q': r['gap']['2s'], 'T': r['hit_seconds'], 'F': r['gap']['5.09s'], 'H': int(r['hit']),
                         'failure': bool(r['algorithm_error']) or r['failure'], 'cpu_busy': r['cpu_busy']})
    return rows


def metrics(rows, id_set):
    return {cid: {**frozen.last.previous.averages([r for r in rows if r['candidate'] == cid], ('Q','T','F','H')),
                  'failures': sum(r['failure'] for r in rows if r['candidate'] == cid)} for cid in id_set}


def valid(score):
    return not score['failures'] and all(score[k] is not None for k in ('Q','T','F','H'))


def choose(arm, past, scores):
    candidates = [Evaluation(cid, scores[cid]['Q'], scores[cid]['T']) for cid in past if valid(scores[cid])]
    return [row.candidate_id for row in selectors.parents(arm, candidates)] if candidates else []


def improvement(candidate, scores, plan, stage):
    quality_ref = min(scores[c]['Q'] for c in plan['controls'].values())
    fastest = min(scores[c]['T'] for c in plan['controls'].values())
    start = scores[plan['controls'][START]]
    row = scores[candidate]
    if not valid(row):
        return None
    quality, speed = quality_ref-row['Q'], 1-row['T']/fastest
    guards = row['F']-start['F'] <= plan['max_final_loss_pp'] and row['H']-start['H'] >= -plan['max_hit_loss']
    limits = plan[f'{stage}_thresholds']
    q_pass = guards and quality >= limits['quality_pp'] and speed >= -plan['max_time_loss']
    s_pass = guards and speed >= limits['speed_saving'] and quality >= -plan['max_quality_loss_pp']
    return {'quality_gain_pp': quality, 'speed_saving': speed, 'q_pass': q_pass, 's_pass': s_pass,
            'guards': guards, 'rank': max(quality/limits['quality_pp'] if q_pass else 0.,
                                          speed/limits['speed_saving'] if s_pass else 0.)}


def search_pair(name, meter, plan):
    folder = OUT / 'development' / name
    cases = plan['maps'][name]
    by_case = {c['id']: c for c in cases}
    configs = dict(plan['configs'])
    references = list(plan['controls'].values())
    initial = plan['controls'][START]
    base_rows = metric_rows(meter.evaluate(folder, cases, references, configs, 0), by_case)
    scores = metrics(base_rows, references)
    assert all(valid(scores[c]) for c in references)
    histories = {arm: [initial] for arm in ARMS}
    logs, all_rows = [], list(base_rows)
    for step in range(1, plan['evaluations_per_arm']+1):
        stopped()
        active = {arm: choose(arm, histories[arm], scores) for arm in ARMS}
        counterfactual = choose('SO', histories['PARETO'], scores)
        proposals = {}
        for arm in ARMS:
            parents = {cid: configs[cid] for cid in active[arm]}
            used = set(histories[arm]) | set(references)
            proposals[arm] = mutate(parents, used, plan['search_seeds'][name], step, plan)
        ids = list(dict.fromkeys(p['id'] for p in proposals.values()))
        for proposal in proposals.values():
            cid = proposal['id']
            assert configs.setdefault(cid, proposal['spec']) == proposal['spec']
        novel = [cid for cid in active['PARETO'] if cid not in counterfactual and cid not in active['SO']]
        different = len(ids) == 2 and bool(novel) and proposals['PARETO']['mutated_parent'] in novel
        record = {'round': step, 'parents': active, 'quality_on_pareto_history': counterfactual,
                  'proposals': proposals, 'pareto_only_parents': novel, 'effective_divergence': different}
        # Save the two proposals before opening their timing records.
        path = folder / f'round_{step:02}_proposals.json'
        if path.exists():
            assert read(path) == record
        else:
            write(path, record)
        missing = [cid for cid in ids if cid not in scores]
        if missing:
            # Already timed candidates count toward either arm's allocation without rerunning them.
            measured = meter.evaluate(folder, cases, missing, configs, step+REPETITIONS.index(name))
            new_rows = metric_rows(measured, by_case)
            scores.update(metrics(new_rows, missing))
            all_rows.extend(new_rows)
        for arm in ARMS:
            histories[arm].append(proposals[arm]['id'])
        logs.append({**record, 'scores': {cid: scores[cid] for cid in ids}})
        write(folder / 'search_progress.json', {'rounds': logs, 'histories': histories})
        write(OUT / 'state.json', {'status': 'running', 'stage': 'development', 'current_pair': name,
                                   'round': step, 'total_pairs': len(REPETITIONS), 'api_calls': 0})
        if step == 1 or step % 3 == 0:
            print(f'{name}: {step}/{plan["evaluations_per_arm"]} paired search rounds', flush=True)
    assert all(len(history) == len(set(history)) == plan['evaluations_per_arm']+1 for history in histories.values())
    runner.csv_atomic(folder / 'per_seed.csv', all_rows)
    assert len(all_rows) == len(scores)*8 == len(list((folder/'raw').glob('*.json')))
    nominations = {}
    for arm in ARMS:
        eligible = [cid for cid in [*references, *histories[arm][1:]] if valid(scores[cid])]
        front = freeze(Evaluation(cid, scores[cid]['Q'], scores[cid]['T']) for cid in eligible)['front']
        nominees = []
        for cid in front:
            if cid in references:
                continue
            gain = improvement(cid, scores, plan, 'dev')
            if gain and (gain['q_pass'] or gain['s_pass']):
                nominees.append((cid, gain))
        if nominees:
            cid, score = min(nominees, key=lambda c: (-c[1]['rank'], c[0]))
            nominations[arm] = {'id': cid, 'spec': configs[cid], 'development_gain': score}
        else:
            nominations[arm] = None
    return {'scores': scores, 'histories': histories, 'rounds': logs, 'nominees': nominations,
            'configs': configs, 'official_new_trials': len(all_rows)-len(base_rows), 'control_trials': len(base_rows)}


def holdout_stats(rows, ids, cases, plan):
    scores = metrics(rows, ids)
    assert all(valid(scores[c]) for c in plan['controls'].values())
    quality_ref = min(plan['controls'].values(), key=lambda c: (scores[c]['Q'], c))
    speed_ref = min(plan['controls'].values(), key=lambda c: (scores[c]['T'], c))
    start = plan['controls'][START]
    b = base.bootstrap(cases, plan)
    values = {}
    for cid in ids:
        keyed = {c['id']: [r for r in rows if r['map'] == c['id'] and r['candidate'] == cid] for c in cases}
        assert all(len(own) == 2 for own in keyed.values())
        per_map = [frozen.last.previous.averages(own, ('Q','T','F','H')) for own in keyed.values()]
        values[cid] = {k: np.array([r[k] for r in per_map], dtype=float) for k in ('Q','T','F','H')}
    result = {}
    for cid in ids:
        if cid in plan['controls'].values():
            continue
        point = improvement(cid, scores, plan, 'confirm')
        if point is None:
            result[cid] = {'practical_confirmed': False, 'failure': True}
            continue
        v = values[cid]
        q = runner.stats(values[quality_ref]['Q']-v['Q'], b)
        t = runner.stats(v['T'], b, values[speed_ref]['T'])
        f = runner.stats(v['F']-values[start]['F'], b)
        h = runner.stats(100*(v['H']-values[start]['H']), b)
        result[cid] = {'point': point, 'quality_interval': q, 'time_ratio_interval': t,
                       'final_loss_interval': f, 'hit_delta_pp_interval': h,
                       'practical_confirmed': (point['q_pass'] and q['ci95'][0]>0)
                       or (point['s_pass'] and t['ci95'][1]<1)}
    return {'scores': scores, 'quality_reference': quality_ref, 'speed_reference': speed_ref, 'comparisons': result}


def confirmation(meter, plan, nominations, development_hash):
    frozen_path = OUT / 'frozen_nominees.json'
    artifact = {'protocol_sha256': sha(PLAN), 'development_sha256': development_hash, 'nominees': nominations}
    if frozen_path.exists():
        assert read(frozen_path) == artifact
    else:
        write(frozen_path, artifact)
    configs = dict(plan['configs'])
    for pair in nominations.values():
        for n in pair.values():
            if n:
                assert identifier(n['spec']) == n['id']
                configs[n['id']] = n['spec']
    new_ids = sorted(set(configs)-set(plan['controls'].values()))
    if not new_ids:
        return None
    folder = OUT / 'holdout'
    cases = plan['maps']['holdout']
    ids = [*plan['controls'].values(), *new_ids]
    write(OUT / 'state.json', {'status': 'running', 'stage': 'holdout', 'candidates': len(ids), 'api_calls': 0})
    print(f'Frozen {len(new_ids)} unique new nominees. Starting independent validation.', flush=True)
    rows = metric_rows(meter.evaluate(folder, cases, ids, configs, 0), {c['id']: c for c in cases})
    runner.csv_atomic(folder / 'per_seed.csv', rows)
    assert len(rows) == 24*len(ids) == len(list((folder/'raw').glob('*.json')))
    return {**holdout_stats(rows, ids, cases, plan), 'measurements': len(rows), 'new_candidates': len(new_ids)}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan = prepare()
    status = OUT / 'state.json'
    if status.exists() and read(status)['status'] == 'completed':
        print('Equal-budget pilot already completed.', flush=True)
        return 0
    began = time.perf_counter()
    earlier = sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    engine = base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA, allow_pickle=False) as archive:
            validate(archive, plan, aco, models)
            meter = Measurements(archive, plan, solve, aco, models)
            reps = {}
            for name in REPETITIONS:
                path = OUT / 'development' / name / 'complete.json'
                if path.exists():
                    wrapper = load_block(path, {'protocol_sha256': sha(PLAN), 'pair': name})
                    reps[name] = wrapper['result']
                else:
                    result = search_pair(name, meter, plan)
                    save_block(path, {'identity': {'protocol_sha256': sha(PLAN), 'pair': name}, 'result': result})
                    reps[name] = result
            dev = OUT / 'development_summary.json'
            write(dev, reps)
            nominees = {name: row['nominees'] for name, row in reps.items()}
            confirmed = confirmation(meter, plan, nominees, sha(dev))
        counts = {name: sum(r['effective_divergence'] for r in value['rounds']) for name, value in reps.items()}
        quality_seen = {cid for row in reps.values() for cid in row['histories']['SO']}
        unique_pareto = sorted({row['PARETO']['id'] for row in nominees.values()
                                if row['PARETO'] and row['PARETO']['id'] not in quality_seen})
        good = [cid for cid in unique_pareto if confirmed and confirmed['comparisons'][cid]['practical_confirmed']]
        recommend = sum(n>0 for n in counts.values()) >= plan['divergence_gate'] and bool(good)
        invalid = Counter(attempt['reason'] for path in OUT.rglob('attempts/*.json')
                          if (attempt := read(path)['row'])['reason'] is not None)
        write(OUT / 'summary.json', {'protocol_sha256': sha(PLAN), 'divergent_rounds': counts,
                                     'development_new_trials': sum(r['official_new_trials'] for r in reps.values()),
                                     'development_control_trials': sum(r['control_trials'] for r in reps.values()),
                                     'development_eval_slots': 2*len(REPETITIONS)*plan['evaluations_per_arm'],
                                     'pareto_exclusive_nominees': unique_pareto, 'confirmed_unique_pareto': good,
                                     'recommend_formal_comparison': recommend, 'holdout': confirmed,
                                     'invalid_attempts': dict(invalid),
                                     'session_seconds': earlier+time.perf_counter()-began, 'api_calls': 0})
        write(status, {'status': 'completed', 'development_pairs': len(reps), 'holdout_completed': confirmed is not None,
                       'api_calls': 0})
        print(f'Equal-budget pilot complete. Formal comparison recommended: {recommend}', flush=True)
        return 0
    except InterruptedError as exc:
        current = read(status) if status.exists() else {}
        write(status, {**current, 'status': 'paused', 'reason': str(exc), 'api_calls': 0})
        print(f'Paused: {exc}', flush=True)
        return 0
    finally:
        write(OUT / f'session_{time.time_ns()}.json', {'seconds': time.perf_counter()-began})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            sys.exit(run(args.resume))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
