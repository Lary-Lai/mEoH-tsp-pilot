"""Run the locked 75/25 zero-API search, with timing sentinels and independent validation."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_408_timing as calibration
import c_repair_equal_budget_pilot as pilot
from final_archive import Evaluation, freeze
import numpy as np
import torch

base, runner = pilot.base, pilot.runner
read, write, sha = pilot.read, pilot.write, pilot.sha
save_block, load_block = pilot.save_block, pilot.load_block
OUT = pilot.OUT.parent / '20261204_408附近定向零API搜索与独立复验'
PLAN, DATA = OUT/'protocol.json', OUT/'cases.npz'
DESIGN = Path(__file__).with_name('实验流程设计_复验408与独有候选定向搜索_20261204.txt')
REPS, ARMS = pilot.REPETITIONS, pilot.ARMS
REF, GUIDE = pilot.START, '408e16076f'


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    replay, single, check = (read(p) for p in (pilot.PLAN, calibration.previous.PLAN, calibration.PLAN))
    for former in (replay, single, check):
        base.timing.verify(former)
    assert read(calibration.OUT/'summary.json')['recovery_gate_passed']
    assert read(calibration.previous.OUT/'state.json')['status'] == 'completed'
    controls = {REF:single['config_ids'][calibration.previous.REF], GUIDE:single['config_ids'][calibration.previous.NEW]}
    specs = {controls[REF]:single['specs'][calibration.previous.REF], controls[GUIDE]:single['specs'][calibration.previous.NEW]}
    assert all(pilot.identifier(spec)==cid for cid,spec in specs.items())
    assert controls[REF]==replay['controls'][pilot.START]
    masks = {**dict.fromkeys(REPS,2), 'holdout':4}
    cases = base.timing.datasets(DATA,masks,8526120400)
    with np.load(DATA,allow_pickle=False) as data:
        fingerprints = {k:base.fingerprint(data[k]) for k in data.files}
    fresh = set(fingerprints.values())
    assert len(fresh)==len(fingerprints)==48
    history = set(Path(p).resolve() for p in replay['deduplicated_against'])
    history.update(p.resolve() for p in OUT.parent.rglob('*.npz') if p.resolve()!=DATA.resolve())
    history.update(p.resolve() for p in (runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history):
        with np.load(path,allow_pickle=False) as ar:
            for k in ar.files:
                try:
                    coords=ar[k]
                except ValueError:
                    continue
                if coords.shape[-2:]==(400,2) and coords.dtype.kind in 'fiu':
                    assert not any(base.fingerprint(p) in fresh for p in coords.reshape(-1,400,2)), path
    rng=random.Random(1956120401)
    for i,(stage,batch) in enumerate(cases.items()):
        assert Counter(c['dist'] for c in batch)==dict.fromkeys(base.DIST,masks[stage])
        rng.shuffle(batch)
        for j,c in enumerate(batch):
            c['coordinate_seed']=c.pop('seed')+3000000000
            c['coordinate_sha256']=fingerprints[c['id']]
            c['solver_seeds']=[1956120500+100*i+2*j+k for k in range(2 if stage=='holdout' else 1)]
    sentinels=[]
    extra_paths=[]
    for dist in ('uniform','cluster3'):
        ex=next(x for x in check['examples'] if x['archive']=='confirmation' and x['dist']==dist)
        path=calibration.OUT/'raw'/f'{ex["case"]}_{ex["seed"]}.json'
        tag={'protocol_sha256':sha(calibration.PLAN),'case':ex['case'],'seed':ex['seed'],'archive':ex['archive']}
        observed=load_block(path,tag)
        target={}
        for label in (calibration.previous.REF,calibration.previous.NEW):
            runs=[t['data']['iterations_at'] for t in observed['runs'] if t['arm']==label and t['mode']=='timed']
            assert len(runs)==2
            target[controls[REF if label==calibration.previous.REF else GUIDE]]={
                k:float(np.mean([r[k] for r in runs])) for k in ('2s','5.09s')}
        sentinels.append({**ex,'calibrated_counts':target})
        extra_paths.append(path)
    mutation = {k:replay['mutation'][k] for k in ('bounds','discrete','local_continuous_fraction','max_draws_per_round')}
    mutation.update(guide_probability=.25, local_constructor_count=[1,2], structure_count=[0,1,2],
                    guide_window={'mix':[.29,.38], 'rank_power':[1.25,1.4], 'density_power':[.70,.84],'k':[7,8,9]})
    locked=[Path(__file__),DESIGN,DATA,pilot.PLAN,calibration.PLAN,calibration.OUT/'summary.json',
            calibration.previous.PLAN,calibration.previous.DATA,*extra_paths]
    preserve=('ants','directed_neighbors','accept_epsilon','deadlines','baseline_iterations','target_iterations',
              'target_seed_offset','cpu_limit','attempt_limit','references','max_time_loss','max_quality_loss_pp',
              'max_final_loss_pp','max_hit_loss','dev_thresholds','confirm_thresholds','divergence_gate','torch_threads')
    plan={k:replay[k] for k in preserve}
    plan.update(files={**single['files'],**check['files'],**{str(p):sha(p) for p in locked}},maps=cases,
                controls=controls,configs=specs,mutation=mutation,sentinels=sentinels,evaluations_per_arm=16,
                search_seeds=dict(zip(REPS,range(1956120601,1956120605))),bootstrap_seed=1956120612,
                bootstrap_draws=20000,deduplicated_against=list(map(str,sorted(history))),
                throughput_fraction=.8,minimum_sentinel_hit_rate=.75,max_stage_attempts=2,api_calls=0)
    write(PLAN,plan)
    return plan


def stop():
    if (OUT/'STOP').exists():
        raise InterruptedError('stop_requested')
    if base.monitor.dd2_running():
        raise InterruptedError('DD2')


class Measurements(pilot.Measurements):
    """Reuse paired timing and archive serialization with the current run's provenance."""

    def __init__(self,archive,plan,solve,aco,models):
        super().__init__(archive,plan,solve,aco,models)
        self.protocol_hash=sha(PLAN)

    def block(self,folder,case,seed,order,configs):
        stop()
        return super().block(folder,case,seed,order,configs)


def mutate(parents, seen, seed, step, plan):
    rules=plan['mutation']
    rng=random.Random(seed*100+step)
    use_guide=rng.random()<rules['guide_probability']
    ordered=sorted(parents)
    for attempt in range(1,rules['max_draws_per_round']+1):
        parent=rng.choice(ordered)
        spec=dict(plan['configs'][plan['controls'][GUIDE]] if use_guide else parents[parent])
        if use_guide:
            for k, values in rules['guide_window'].items():
                spec[k]=rng.choice(values) if k=='k' else rng.uniform(*values)
        else:
            keys=rng.sample(pilot.PARAMS,rng.choice(rules['local_constructor_count']))
            for k in keys:
                low,high=rules['bounds'][k]
                extent=(high-low)*rules['local_continuous_fraction']
                delta=rng.choice((-1,1)) if k=='k' else rng.uniform(-extent,extent)
                spec[k]=min(high,max(low,spec[k]+delta))
        for k in rng.sample(list(rules['discrete']),rng.choice(rules['structure_count'])):
            spec[k]=rng.choice(rules['discrete'][k])
        spec=pilot.normalize(spec,rules)
        cid=pilot.identifier(spec)
        if cid not in seen:
            return {'id':cid,'spec':spec,'branch':'guide' if use_guide else 'parent',
                    'mutated_parent':None if use_guide else parent,'draws':attempt}
    raise ValueError(f'Could not find new configuration in round {step}')


def sentinel(folder, archive, aco, plan):
    status=folder/'result.json'
    if status.exists():
        return read(status)
    ids=list(plan['controls'].values())
    configs=plan['configs']
    rows=[]
    for ex in plan['sentinels']:
        stop()
        points=archive[ex['case']]
        assert base.fingerprint(points)==ex['fingerprint']
        order=ids if ex['dist']=='uniform' else ids[::-1]
        for cid in order:
            before=base.monitor.ticks()
            actual=pilot.trajectory(points,ex['seed'],configs[cid],aco,ex['reference'],plan)
            after=base.monitor.ticks()
            busy=1-(after[0]-before[0])/max(1,after[1]-before[1])
            rows.append({'map':ex['case'],'id':cid,'actual':actual,'cpu_busy':busy,
                         'calibrated_counts':ex['calibrated_counts'][cid]})
    acceptable={}
    for cid in ids:
        own=[r for r in rows if r['id']==cid]
        acceptable[cid]=all(not r['actual']['algorithm_error'] and r['cpu_busy']<=plan['cpu_limit'] for r in own)
        acceptable[cid]&=all(np.mean([r['actual']['iterations_at'][k] for r in own])>=
                             plan['throughput_fraction']*np.mean([r['calibrated_counts'][k] for r in own])
                             for k in ('2s','5.09s'))
        acceptable[cid]&=float(np.mean([r['actual']['hit'] for r in own]))>=plan['minimum_sentinel_hit_rate']
    result={'passed':all(acceptable.values()),'by_control':acceptable,'runs':rows,'protocol_sha256':sha(PLAN)}
    write(status,result)
    return result


def calibrated(stage, work, archive, aco, plan):
    root=OUT/stage
    root.mkdir(parents=True,exist_ok=True)
    path=root/'accepted.json'
    if path.exists():
        return load_block(path,{'protocol_sha256':sha(PLAN),'stage':stage})['result']
    for idx in range(plan['max_stage_attempts']):
        stop()
        folder=root/f'attempt_{idx:02}'
        before=folder/'sentinel_before'
        after=folder/'sentinel_after'
        before.mkdir(parents=True,exist_ok=True)
        if not sentinel(before,archive,aco,plan)['passed']:
            print(f'{stage}: initial sentinel failed in attempt {idx+1}',flush=True)
            time.sleep(15)
            continue
        result=work(folder)
        after.mkdir(exist_ok=True)
        if not sentinel(after,archive,aco,plan)['passed']:
            print(f'{stage}: end sentinel failed in attempt {idx+1}; recorded trajectories isolated',flush=True)
            time.sleep(15)
            continue
        tag={'protocol_sha256':sha(PLAN),'stage':stage}
        save_block(path,{'identity':tag,'attempt':idx,'result':result,
                         'before_sha256':sha(before/'result.json'),'after_sha256':sha(after/'result.json')})
        return result
    raise InterruptedError(f'timing_sentinel_failed:{stage}')


def validate(archive,aco,plan):
    path=OUT/'acceptance.json'
    if path.exists():
        assert read(path)['protocol_sha256']==sha(PLAN)
        return
    ex=plan['sentinels'][0]
    points=archive[ex['case']]
    assert base.fingerprint(points)==ex['fingerprint']
    for cid,spec in plan['configs'].items():
        assert pilot.identifier(spec)==cid
        result=pilot.trajectory(points,ex['seed'],spec,aco,ex['reference'],plan,fixed=48)
        assert not result['algorithm_error'] and len(result['trace'])==48
        pilot.frozen.verify_repairs(result,2,dict(plan,pairs_per_repair=256),timed=False)
    start=plan['controls'][REF]
    parent={start:plan['configs'][start]}
    seed=plan['search_seeds'][REPS[0]]
    branches=set()
    for step in range(1,17):
        args=(parent,set(plan['configs']),seed,step,plan)
        made=mutate(*args)
        assert made==mutate(*args) and made['id'] not in plan['configs']
        branches.add(made['branch'])
    assert branches=={'guide','parent'}
    write(path,{'protocol_sha256':sha(PLAN),'two_controls_48_iterations':True,
                'two_mutation_branches_deterministic':True})
    print('Acceptance complete: control trajectories and shared mutation.',flush=True)


def search_pair(folder,name,meter,plan):
    cases=plan['maps'][name]
    lookup={c['id']:c for c in cases}
    configs=dict(plan['configs'])
    controls=list(plan['controls'].values())
    initial=plan['controls'][REF]
    base_rows=pilot.metric_rows(meter.evaluate(folder,cases,controls,configs,0),lookup)
    scores=pilot.metrics(base_rows,controls)
    assert all(pilot.valid(scores[c]) for c in controls)
    histories={arm:[initial] for arm in ARMS}
    logs, all_rows = [], list(base_rows)
    for step in range(1,plan['evaluations_per_arm']+1):
        stop()
        parent={arm:pilot.choose(arm,histories[arm],scores) for arm in ARMS}
        alternative=pilot.choose('SO',histories['PARETO'],scores)
        proposals={arm:mutate({c:configs[c] for c in parent[arm]},set(histories[arm])|set(controls),
                              plan['search_seeds'][name],step,plan) for arm in ARMS}
        assert proposals['SO']['branch']==proposals['PARETO']['branch']
        ids=list(dict.fromkeys(prop['id'] for prop in proposals.values()))
        for prop in proposals.values():
            assert configs.setdefault(prop['id'],prop['spec'])==prop['spec']
        novel=[c for c in parent['PARETO'] if c not in alternative and c not in parent['SO']]
        actual=proposals['PARETO']['mutated_parent']
        effective=len(ids)==2 and actual in novel
        frozen_round={'step':step,'parents':parent,'quality_on_pareto_history':alternative,
                      'proposals':proposals,'pareto_only_parents':novel,'effective_divergence':effective}
        path=folder/f'round_{step:02}_proposals.json'
        if path.exists():
            assert read(path)==frozen_round
        else:
            write(path,frozen_round)
        missing=[c for c in ids if c not in scores]
        if missing:
            runs=meter.evaluate(folder,cases,missing,configs,step+REPS.index(name))
            rows=pilot.metric_rows(runs,lookup)
            scores.update(pilot.metrics(rows,missing))
            all_rows.extend(rows)
        for arm in ARMS:
            histories[arm].append(proposals[arm]['id'])
        logs.append({**frozen_round,'scores':{c:scores[c] for c in ids}})
        write(folder/'search_progress.json',{'rounds':logs,'histories':histories})
        write(OUT/'state.json',{'status':'running','stage':'development','pair':name,
                               'round':step,'rounds':plan['evaluations_per_arm'],'api_calls':0})
        if step==1 or step%4==0:
            print(f'{name}: {step}/{plan["evaluations_per_arm"]} paired rounds',flush=True)
    assert all(len(h)==len(set(h))==17 and len(set(h)&set(controls))==1 for h in histories.values())
    runner.csv_atomic(folder/'per_seed.csv',all_rows)
    assert len(all_rows)==len(scores)*8==len(list((folder/'raw').glob('*.json')))
    nominees={}
    for arm in ARMS:
        candidates=[c for c in (*controls,*histories[arm][1:]) if pilot.valid(scores[c])]
        front=freeze(Evaluation(c,scores[c]['Q'],scores[c]['T']) for c in candidates)['front']
        eligible=[]
        for c in front:
            if c in controls:
                continue
            gain=pilot.improvement(c,scores,plan,'dev')
            if gain and (gain['q_pass'] or gain['s_pass']):
                eligible.append((c,gain))
        if eligible:
            cid,gain=min(eligible,key=lambda x:(-x[1]['rank'],x[0]))
            nominees[arm]={'id':cid,'spec':configs[cid],'development_gain':gain}
        else:
            nominees[arm]=None
    return {'histories':histories,'scores':scores,'configs':configs,'rounds':logs,'nominees':nominees,
            'new_trials':len(all_rows)-len(base_rows),'control_trials':len(base_rows)}


def independent(folder,meter,plan,configs,ids):
    cases=plan['maps']['holdout']
    measured=meter.evaluate(folder,cases,ids,configs,0)
    rows=pilot.metric_rows(measured,{c['id']:c for c in cases})
    assert len(rows)==len(ids)*32==len(list((folder/'raw').glob('*.json')))
    runner.csv_atomic(folder/'per_seed.csv',rows)
    scores=pilot.metrics(rows,ids)
    controls=list(plan['controls'].values())
    assert all(pilot.valid(scores[c]) for c in controls)
    draws=base.bootstrap(cases,plan)
    grouped={cid:{case['id']:[] for case in cases} for cid in ids}
    for r in rows:
        grouped[r['candidate']][r['map']].append(r)
    means={}
    for cid,chosen in grouped.items():
        assert all(len(r)==2 for r in chosen.values())
        v=[pilot.frozen.last.previous.averages(own,('Q','T','F','H')) for own in chosen.values()]
        means[cid]={k:np.array([r[k] for r in v],dtype=float) for k in ('Q','T','F','H')}
    comparisons={}
    for cid in ids:
        if cid in controls:
            continue
        point=pilot.improvement(cid,scores,plan,'confirm')
        if point is None:
            comparisons[cid]={'practical_confirmed':False,'failure':True}
            continue
        x=means[cid]
        against={}
        for ref in controls:
            y=means[ref]
            against[ref]={'quality_gain_pp':runner.stats(y['Q']-x['Q'],draws),
                          'time_ratio':runner.stats(x['T'],draws,y['T']),
                          'final_gap_loss_pp':runner.stats(x['F']-y['F'],draws),
                          'hit_delta_pp':runner.stats(100*(x['H']-y['H']),draws)}
        q_ok=point['q_pass'] and all(c['quality_gain_pp']['ci95'][0]>0 for c in against.values())
        s_ok=point['s_pass'] and all(c['time_ratio']['ci95'][1]<1 for c in against.values())
        comparisons[cid]={'point':point,'against_controls':against,'quality_confirmed':q_ok,
                          'speed_confirmed':s_ok,'practical_confirmed':q_ok or s_ok}
    return {'scores':scores,'comparisons':comparisons,'measurements':len(rows),'candidates':len(ids)-2,
            'quality_ref':min(controls,key=lambda c:(scores[c]['Q'],c)),
            'speed_ref':min(controls,key=lambda c:(scores[c]['T'],c))}


def confirm(meter,archive,aco,plan,reps,dev_hash):
    frozen={'protocol_sha256':sha(PLAN),'development_sha256':dev_hash,
            'nominees':{key:r['nominees'] for key,r in reps.items()}}
    path=OUT/'frozen_nominees.json'
    if path.exists():
        assert read(path)==frozen
    else:
        write(path,frozen)
    configs=dict(plan['configs'])
    for pair in frozen['nominees'].values():
        for n in pair.values():
            if n is not None:
                assert pilot.identifier(n['spec'])==n['id']
                configs[n['id']]=n['spec']
    new=sorted(set(configs)-set(plan['configs']))
    if not new:
        return frozen,None
    ids=[*plan['controls'].values(),*new]
    write(OUT/'state.json',{'status':'running','stage':'holdout','candidates':len(ids),'api_calls':0})
    print(f'{len(new)} new nominees frozen; independent holdout initiated.',flush=True)
    result=calibrated('holdout',lambda folder:independent(folder,meter,plan,configs,ids),archive,aco,plan)
    return frozen,result


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan=prepare()
    state=OUT/'state.json'
    if state.exists() and read(state)['status']=='completed':
        print('Directed search already completed.',flush=True)
        return 0
    before=time.perf_counter()
    earlier=sum(read(p)['seconds'] for p in OUT.glob('session_*.json'))
    engine=base.previous.engine
    engine.source=lambda cid:Path(plan['references'][cid])
    solve,aco=base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    models={cid:engine.model(cid) for cid in plan['references']}
    try:
        with np.load(DATA,allow_pickle=False) as dataset, np.load(calibration.previous.DATA,allow_pickle=False) as sentinel_archive:
            validate(sentinel_archive,aco,plan)
            meter=Measurements(dataset,plan,solve,aco,models)
            reps={}
            for rep in REPS:
                reps[rep]=calibrated(rep,lambda folder:search_pair(folder,rep,meter,plan),sentinel_archive,aco,plan)
            dev=OUT/'development_summary.json'
            write(dev,reps)
            archive,confirmation=confirm(meter,sentinel_archive,aco,plan,reps,sha(dev))
        differences={rep:sum(row['effective_divergence'] for row in value['rounds']) for rep,value in reps.items()}
        so_seen={cid for rep in reps.values() for cid in rep['histories']['SO']}
        unique=sorted({p['PARETO']['id'] for p in archive['nominees'].values()
                       if p['PARETO'] and p['PARETO']['id'] not in so_seen})
        reproduced=[c for c in unique if confirmation and confirmation['comparisons'][c]['practical_confirmed']]
        recommended=sum(n>0 for n in differences.values())>=plan['divergence_gate'] and bool(reproduced)
        sentinel_checks={p.parent.parent.name+'/'+p.parent.name:read(p)['passed']
                         for p in OUT.rglob('sentinel_*/result.json')}
        retry=Counter(r['reason'] for p in OUT.rglob('attempts/*.json')
                      if (r:=read(p)['row'])['reason'] is not None)
        write(OUT/'summary.json',{'protocol_sha256':sha(PLAN),'divergent_rounds':differences,
                                  'development_eval_slots':2*len(REPS)*plan['evaluations_per_arm'],
                                  'development_new_trials':sum(r['new_trials'] for r in reps.values()),
                                  'development_control_trials':sum(r['control_trials'] for r in reps.values()),
                                  'pareto_exclusive_nominees':unique,'confirmed_unique_pareto':reproduced,
                                  'recommend_formal_comparison':recommended,'holdout':confirmation,
                                  'sentinels':sentinel_checks,'retry_attempts':dict(retry),
                                  'session_seconds':earlier+time.perf_counter()-before,'api_calls':0})
        write(state,{'status':'completed','development_pairs':len(reps),'holdout_completed':confirmation is not None,
                     'api_calls':0})
        print(f'Directed search complete. Formal comparison recommended: {recommended}',flush=True)
        return 0
    except InterruptedError as exc:
        progress=read(state) if state.exists() else {}
        write(state,{**progress,'status':'paused','reason':str(exc),'api_calls':0})
        print(f'Paused: {exc}',flush=True)
        return 0
    finally:
        write(OUT/f'session_{time.time_ns()}.json',{'seconds':time.perf_counter()-before})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            sys.exit(run(args.resume))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
