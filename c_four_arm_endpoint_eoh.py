"""Matched-budget endpoint search. Each LLM call selects one legal mutation."""
import http.client
import json
import msvcrt
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_adaptive_refinement_directed_screen as timed
import c_shared_refinement_equal_budget as previous
import online_search as online

p = timed.prior
SMOKE = '--smoke' in sys.argv
ARMS = ('GEN', 'QUALITY', 'SPEED', 'PARETO')
REPS = ('pair1',) if SMOKE else tuple(f'pair{i}' for i in range(1, 5))
ROUNDS = 2 if SMOKE else 16
ROOT = timed.OUT.with_name('20261207_四组等预算EoH')
OUT = ROOT / ('acceptance' if SMOKE else 'online')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
SOURCE = timed.OUT.with_name('20261207_质量速度两端独立配对')


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    endpoints = p.read(SOURCE / 'summary.json')
    plan = p.read(SOURCE / 'protocol.json')
    p.base.timing.verify(plan)
    quality, speed = endpoints['quality'], endpoints['speed']
    assert plan['configs'][quality]['refine_at'] == 1.5
    masks = {**dict.fromkeys(REPS, 1), 'holdout': 1 if SMOKE else 6}
    maps = p.base.timing.datasets(DATA, masks, 9927127000 if SMOKE else 9936127000)
    with p.np.load(DATA, allow_pickle=False) as new:
        hashes = {k:p.base.fingerprint(new[k]) for k in new.files}
    assert len(set(hashes.values())) == len(hashes)
    for path in OUT.parent.parent.rglob('*.npz'):
        if path.resolve() == DATA.resolve():
            continue
        with p.np.load(path, allow_pickle=False) as old:
            for key in old.files:
                try:
                    points = old[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in set(hashes.values())
                                   for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2166120702)
    for index, (name, cases) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(p.base.DIST, masks[name])
        rng.shuffle(cases)
        for pos, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2166121000 + index*100 + 2*pos + n
                                    for n in range(2 if name == 'holdout' and not SMOKE else 1)]
    files = [Path(__file__), DATA, SOURCE / 'protocol.json', SOURCE / 'summary.json',
             previous.PLAN, Path(previous.__file__), Path(online.__file__)]
    plan.update(files={**plan['files'], **{str(f):p.sha(f) for f in files}},
                arms=list(ARMS), rounds=ROUNDS, maps=maps,
                seed_ids=[quality, speed],
                search_seeds={r:2166122000+i for i,r in enumerate(REPS)},
                mutation=p.read(previous.PLAN)['mutation'], bootstrap_draws=1000 if SMOKE else 20000,
                bootstrap_seed=2166122500, model=online.MODEL, mode='smoke' if SMOKE else 'online',
                gates={'quality_gain_pp':.25,'speed_saving':.10,'speed_quality_loss_pp':.25,
                       'hit_loss':.05,'min_positive_repeats_for_scale_up':3},
                feedback='same objective fields for all arms; selection differs',
                generator='one LLM selects one of 6 deterministic bounded mutations',
                failed_slot_policy='invalid or unsuccessful reply consumes one slot; no replacement',
                token_budget_per_call=256)
    p.write(PLAN, plan)
    return plan


def stop():
    p.bind(p.stop, OUT=OUT)()


class Measurements(timed.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=p.trajectory, stopped=stop)


def eligible(cid, scores, plan, role):
    row = scores[cid]
    if not p.pilot.valid(row):
        return False
    ref = scores[plan['seed_ids'][role == 'speed']]
    if row['H'] < ref['H'] - plan['gates']['hit_loss']:
        return False
    return role == 'quality' or row['Q'] <= ref['Q'] + plan['gates']['speed_quality_loss_pp']


def ranked(ids, scores, plan, role):
    keys = ('Q','T') if role == 'quality' else ('T','Q')
    return sorted((cid for cid in ids if eligible(cid, scores, plan, role)),
                  key=lambda cid: (*[scores[cid][k] for k in keys], cid))


def parents(arm, history, scores, plan):
    starts = plan['seed_ids']
    if arm == 'GEN':
        return starts
    pool = [*starts, *history]
    if arm == 'QUALITY':
        return ranked(pool, scores, plan, 'quality')[:2]
    if arm == 'SPEED':
        return ranked(pool, scores, plan, 'speed')[:2]
    return p.pilot.choose('PARETO', pool, scores)


def options(parent_ids, configs, seen, seed, step, plan):
    found = []
    parent_specs = {cid:configs[cid] for cid in parent_ids}
    for index in range(6):
        item = previous.mutate(parent_specs, seen | {x['id'] for x in found},
                               seed + index*10000, step, plan)
        found.append(item)
    return found


def propose(folder, arm, step, parent_ids, menu, configs, scores, plan):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{step:02}_{arm}.json'
    pending = path.with_suffix('.submitted')
    identity = {'parents':parent_ids, 'menu':[item['id'] for item in menu], 'model':plan['model']}
    if path.exists():
        saved = p.read(path)
        assert saved['identity'] == identity
        return saved['selected']
    if pending.exists():
        raise InterruptedError(f'API submission needs reconciliation: {pending.name}')
    if SMOKE:
        result = {'identity':identity,'selected':0,'usage':{},'status':'mock'}
    else:
        feedback = [{'spec':configs[cid],'metrics':{k:scores[cid][k] for k in ('Q','T','H')}}
                    for cid in parent_ids]
        prompt = ('Select one promising TSP400 heuristic variant to evaluate. Lower Q (route gap at 2s) '
                  'and T (seconds to common target) are desirable, with high hit rate H. '
                  'Return only a JSON object with integer key choice, a zero-based index. '
                  + json.dumps({'parent_measurements':feedback, 'options':[x['spec'] for x in menu]}))
        body = {'model':plan['model'], 'messages':[{'role':'user','content':prompt}],
                'temperature':.8, 'max_tokens':plan['token_budget_per_call'],
                'thinking':{'type':'disabled'}, 'response_format':{'type':'json_object'}}
        connection = http.client.HTTPSConnection('api.deepseek.com', timeout=180)
        try:
            connection.connect()
            p.write(pending, identity)
            connection.request('POST','/v1/chat/completions',json.dumps(body),
                               {'Authorization':'Bearer '+online.engine.KEY,'Content-Type':'application/json'})
            reply = connection.getresponse()
            payload = json.loads(reply.read())
        finally:
            connection.close()
        selected = None
        if reply.status == 200:
            try:
                selected = json.loads(payload['choices'][0]['message']['content'])['choice']
            except (IndexError, KeyError, TypeError, ValueError):
                pass
        selected = selected if type(selected) is int and 0 <= selected < len(menu) else None
        result = {'identity':identity,'selected':selected,'usage':payload.get('usage',{}),'status':reply.status}
    p.write(path, result)
    if result['status'] in (401,402,403,429):
        raise InterruptedError(f'API returned HTTP {result["status"]}; paid run paused.')
    return result['selected']


def metrics(meter, folder, cases, ids, configs, offset):
    records = meter.evaluate(folder, cases, ids, configs, offset)
    rows = p.pilot.metric_rows(records, {c['id']:c for c in cases})
    for row, trial in zip(rows, (r for cid in records for r in records[cid])):
        row['measured_solver_seconds'] = trial['result']['seconds']
    return rows, p.pilot.metrics(rows, ids)


def development(meter, rep, plan):
    cases = plan['maps'][rep]
    folder = OUT / rep
    configs = dict(plan['configs'])
    starts = plan['seed_ids']
    development_rows, scores = metrics(meter, folder, cases, starts, configs, 0)
    assert all(p.pilot.valid(scores[cid]) for cid in starts)
    histories = {arm:[] for arm in ARMS}
    ledger = []
    for step in range(1, ROUNDS+1):
        selected = {}
        shift = (step + REPS.index(rep)) % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            stop()
            history = histories[arm]
            pool = parents(arm, history, scores, plan)
            menu = options(pool, configs, set(starts + history), plan['search_seeds'][rep], step, plan)
            choice = propose(folder/'responses', arm, step, pool, menu, configs, scores, plan)
            selected[arm] = None
            if choice is not None:
                item = menu[choice]
                cid = item['id']
                assert configs.setdefault(cid, item['spec']) == item['spec']
                history.append(cid)
                selected[arm] = cid
        unseen = list(dict.fromkeys(cid for cid in selected.values() if cid is not None and cid not in scores))
        if unseen:
            new_rows, extra = metrics(meter, folder, cases, unseen, configs, step)
            development_rows.extend(new_rows)
            scores.update(extra)
        ledger.append(selected)
        p.write(STATE, {'status':'running','stage':'development','rep':rep,'round':step,'rounds':ROUNDS,
                        'api_calls':0 if SMOKE else len(list(OUT.glob('pair*/responses/*.json')))})
        print(f'{rep}: round {step}/{ROUNDS} accepted', flush=True)
    nominations = {}
    for arm, history in histories.items():
        assert len(history) <= ROUNDS and len(history) == len(set(history))
        nominations[arm] = {role:next(iter(ranked(history, scores, plan, role)), None)
                            for role in ('quality','speed')}
    p.runner.csv_atomic(folder/'per_seed.csv', development_rows)
    duration = Counter()
    for row in development_rows:
        duration[row['candidate']] += row['measured_solver_seconds']
    return {'measured_noncontrol_solver_seconds':sum(t for c,t in duration.items() if c not in starts),
            'solver_seconds_by_arm':{arm:sum(duration[c] for c in history) for arm,history in histories.items()},
            'nominations':nominations,'ledger':ledger,'scores':scores,'configs':configs}


def independent(meter, frozen, plan):
    configs = {**plan['configs'], **frozen['configs']}
    starts = plan['seed_ids']
    ids = [*starts, *sorted(frozen['configs'])]
    cases = plan['maps']['holdout']
    rows, scores = metrics(meter, OUT/'holdout', cases, ids, configs, 0)
    assert len(rows) == len(ids)*sum(len(case['solver_seeds']) for case in cases)
    assert all(p.pilot.valid(scores[cid]) for cid in starts)
    p.runner.csv_atomic(OUT/'holdout_per_seed.csv', rows)
    draws = p.base.bootstrap(cases, plan)
    def values(cid, key):
        return p.np.asarray([p.np.mean([row[key] for row in rows
                                      if row['map']==case['id'] and row['candidate']==cid]) for case in cases])
    results = {}
    for rep, arms in frozen['groups'].items():
        comparisons = {}
        for role, ref, key in zip(('quality','speed'), starts, ('Q','T')):
            # Include the original role reference in the union of both single-objective outputs.
            # Every eligible single-objective output is compared, including cross-role nominations.
            singles = {c for arm in ('QUALITY','SPEED') for c in arms[arm].values()
                       if c is not None and eligible(c,scores,plan,role)}
            union = [ref, *sorted(singles-{ref})]
            gen = arms['GEN'][role]
            extra = [gen] if gen and gen not in union and eligible(gen,scores,plan,role) else []
            rows_by_arm = {}
            for arm, nominees in arms.items():
                candidate = nominees[role]
                if candidate is None or not eligible(candidate,scores,plan,role):
                    rows_by_arm[arm] = {'candidate':candidate,'eligible':False}
                    continue
                val = values(candidate,key)
                against = {c:(p.runner.stats(values(c,key)-val,draws) if role=='quality'
                              else p.runner.stats(val,draws,values(c,key))) for c in union+extra}
                fixed = against[ref]
                practical = (fixed['estimate'] >= plan['gates']['quality_gain_pp'] if role=='quality'
                             else fixed['estimate'] <= 1-plan['gates']['speed_saving'])
                beats_union = all(stat['ci95'][0] > 0 if role=='quality' else stat['ci95'][1] < 1
                                  for stat in (against[c] for c in union))
                gen_stats = against.get(gen)
                beats_gen = gen_stats is None or (gen_stats['ci95'][0] > 0 if role=='quality'
                                                   else gen_stats['ci95'][1] < 1)
                rows_by_arm[arm] = {'candidate':candidate,'eligible':True,'against':against,
                                    'practical_vs_fixed':bool(practical),'beats_single_union':bool(beats_union),'beats_gen':bool(beats_gen)}
            comparisons[role] = rows_by_arm
        results[rep] = comparisons
    positive = {role:sum(r[role]['PARETO'].get('practical_vs_fixed',False)
                        and r[role]['PARETO'].get('beats_single_union',False)
                        and r[role]['PARETO'].get('beats_gen',False) for r in results.values())
                for role in ('quality','speed')}
    return {'measurements':len(rows),'scores':scores,'by_repeat':results,'positive_pareto_repeats':positive}


def main():
    began = time.perf_counter()
    if not SMOKE:
        assert p.read(ROOT/'acceptance'/'state.json')['status'] == 'completed'
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE, {'status':'running','stage':'preparation','api_calls':0 if SMOKE else len(list(OUT.glob('pair*/responses/*.json')))})
            plan = prepare()
            p.search.OUT,p.search.PLAN = OUT,PLAN
            p.segmented.POLICY = PLAN
            p.segmented.pinned.set_process_core(p.CORE)
            p.screen.previous.set_highqos()
            stop()
            if not SMOKE and not online.engine.KEY:
                raise InterruptedError('DeepSeek credentials unavailable')
            engine = p.base.previous.engine
            engine.source = lambda cid:Path(plan['references'][cid])
            solve,aco = p.base.previous.search.old.roco.old.fd.fc.setup()
            p.torch.set_num_threads(plan['torch_threads'])
            models = {cid:engine.model(cid) for cid in plan['references']}
            print(f'{plan["mode"]}: frozen protocol ready, {len(REPS)*len(ARMS)*ROUNDS} slots',flush=True)
            with p.np.load(DATA,allow_pickle=False) as archive:
                meter = Measurements(archive,plan,solve,aco,models)
                frozen = {'protocol_sha256':p.sha(PLAN),'groups':{},'configs':{}}
                for rep in REPS:
                    result_path = OUT/rep/'development.json'
                    result = p.read(result_path) if result_path.exists() else development(meter,rep,plan)
                    p.write(result_path,result)
                    frozen['groups'][rep] = result['nominations']
                    for arm in ARMS:
                        for cid in result['nominations'][arm].values():
                            if cid is not None:
                                assert frozen['configs'].setdefault(cid,result['configs'][cid]) == result['configs'][cid]
                selection = OUT/'frozen_finalists.json'
                if selection.exists():
                    assert p.read(selection) == frozen
                else:
                    p.write(selection,frozen)
                responses = [p.read(path) for path in OUT.glob('pair*/responses/*.json')]
                assert len(responses) == len(REPS)*len(ARMS)*ROUNDS
                calls = 0 if SMOKE else len(responses)
                p.write(STATE, {'status':'running','stage':'holdout','api_calls':calls})
                result = independent(meter,frozen,plan)
                totals = Counter()
                for response in responses:
                    totals.update({k:v for k,v in response['usage'].items() if type(v) is int})
                p.write(OUT/'summary.json',{**result,'api_calls':calls,'token_totals':dict(totals),
                                          'session_wall_seconds':time.perf_counter()-began,
                                          'evaluation_slots':len(responses),'protocol_sha256':p.sha(PLAN)})
                p.write(STATE,{'status':'completed','stage':'holdout','api_calls':calls})
        except InterruptedError as exc:
            p.write(STATE,{**p.read(STATE),'status':'paused','reason':str(exc)})
            print(f'Paused: {exc}',flush=True)
        except Exception as exc:
            p.write(STATE,{**p.read(STATE),'status':'error','reason':str(exc)})
            raise


if __name__ == '__main__':
    main()