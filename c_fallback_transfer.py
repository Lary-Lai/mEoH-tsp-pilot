"""Transfer verified fallback acceleration to all strong TSP400 candidates."""
from collections import defaultdict
import hashlib
import msvcrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import c_fallback_overhead_diagnostic as prior

p=prior.p
rescreen=prior.repair.previous
OUT=prior.OUT.with_name('20261208_远邻回退优化_三候选迁移')
PLAN,DATA,STATE=(OUT/k for k in ('protocol.json','cases.npz','state.json'))
DESIGN=Path(__file__).with_name('实验流程设计_远邻回退优化三候选迁移_20261208.txt')
stop=p.bind(p.stop,OUT=OUT)


class Measurements(prior.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=prior.trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=p.read(prior.PLAN)
    reserve=p.read(rescreen.PLAN)
    for module,plan in ((prior,source),(rescreen,reserve)):
        p.base.timing.verify(plan)
        state=p.read(module.STATE)
        assert state['status']=='completed' and state['stage']=='screen'
        assert not (module.OUT/'holdout').exists()
    controls=source['rescreen_controls']
    pairs={role:[parent,f'{role}_fast_fallback'] for role,parent in controls.items()}
    assert len({cid for pair in pairs.values() for cid in pair})==6
    configs={**source['configs'],
             **{fast:{**source['configs'][parent],'fallback_mode':'fallback_combined'}
                for parent,fast in pairs.values()}}
    # These blocks were frozen before earlier screens and never timed.
    schedule=[('smoke',rescreen,reserve,'holdout1')]
    schedule.extend((f'screen{i}',rescreen,reserve,f'holdout{i+1}') for i in range(1,4))
    schedule.extend((f'holdout{i}',prior,source,f'holdout{i}') for i in range(1,7))
    maps,coords,seen={}, {}, set()
    for stage,module,plan,origin in schedule:
        cases=[]
        with np.load(module.DATA,allow_pickle=False) as archive:
            for case in plan['maps'][origin]:
                xy=archive[case['id']]
                h=p.base.fingerprint(xy)
                assert h==case['coordinate_sha256'] and h not in seen
                seen.add(h)
                cid=f'{stage}_{case["dist"]}'
                coords[cid]=xy
                cases.append({**case,'id':cid,'reserve_origin':str(module.DATA),'reserve_case':case['id']})
        assert {c['dist'] for c in cases}==set(p.base.DIST)
        maps[stage]=cases
    assert len(seen)==40
    np.savez_compressed(DATA,**coords)
    locked=[Path(__file__),DESIGN,DATA,prior.PLAN,prior.OUT/'summary.json',
            rescreen.PLAN,rescreen.OUT/'summary.json']
    plan={**source,'files':{**source['files'],**{str(path):p.sha(path) for path in locked}},
          'maps':maps,'configs':configs,'transfer_pairs':pairs,'bootstrap_seed':2216120812,
          'transfer_gates':{'own_saving':.03,'global_speed_saving':.10,'q_loss_pp':.25,
                            'hit_loss':.05,'positive_families':3,'max_family_slowdown':.10},
          'api_calls':0}
    p.write(PLAN,plan)
    return plan


def verify_implementation(archive,aco,plan):
    out=OUT/'fixed_iteration_checks.json'
    if out.exists():
        assert p.read(out)['protocol_sha256']==p.sha(PLAN)
        return
    # Fixed-iteration construction is evaluated with time-triggered refinement disabled.
    checks=[]
    for case in plan['maps']['smoke']:
        points=archive[case['id']]
        assert p.base.fingerprint(points)==case['coordinate_sha256']
        for seed in case['solver_seeds']:
            for parent,fast in plan['transfer_pairs'].values():
                records=[]
                for cid in (parent,fast):
                    stop()
                    spec=plan['configs'][cid]
                    digest=hashlib.sha256()
                    base_aco=prior.fallback_solver(aco,spec['fallback_mode']) if spec.get('fallback_mode') else aco
                    class AuditMoves(p.overhead.FastNearMoves):
                        def pick_move(self,prev,mask,require_prob):
                            actions,probs=super().pick_move(prev,mask,require_prob)
                            digest.update(actions.numpy().tobytes())
                            return actions,probs
                    run=p.bind(p.overhead.trajectory,FastNearMoves=AuditMoves)(
                        points,seed,spec,base_aco,{'baseline':1.,'target':0.},plan,fixed=24)
                    assert not run['algorithm_error'] and len(run['trace'])==24 and run['fallback_moves']>0
                    records.append(({key:p.overhead.without_times(run[key]) for key in ('trace','events','repairs')},
                                    run['routes'],run['fallback_moves'],digest.hexdigest()))
                assert records[0]==records[1],(case['id'],seed,parent)
                checks.append({'map':case['id'],'seed':seed,'original':parent,'accelerated':fast,
                               'fallback_moves':records[0][2],'action_digest':records[0][3]})
    p.write(out,{'protocol_sha256':p.sha(PLAN),'fixed_iterations':24,'pairs':checks})
    print('Fixed-iteration move, pheromone, repair and route parity verified.',flush=True)


def assess(rows,cases,plan,confirmed):
    pairs=plan['transfer_pairs']
    ids=[cid for pair in pairs.values() for cid in pair]
    fixed_speed=pairs['speed'][0]
    scores=p.pilot.metrics(rows,ids)
    assert all(p.pilot.valid(scores[parent]) for parent,fast in pairs.values())
    grouped=defaultdict(list)
    for row in rows:
        grouped[row['candidate'],row['map']].append(row)
    assert len(grouped)==len(cases)*len(ids) and all(len(v)==2 for v in grouped.values())
    keys=('Q','T','H')
    values={cid:{metric:np.array([np.mean([r[metric] for r in grouped[cid,c['id']]]) for c in cases])
                 for metric in keys} for cid in ids if p.pilot.valid(scores[cid])}
    draws=p.base.bootstrap(cases,plan)
    limits=plan['transfer_gates']

    def comparison(cid,ref,threshold):
        x,y=values[cid],values[ref]
        rate=p.runner.stats(x['T'],draws,y['T'])
        q=p.runner.stats(x['Q']-y['Q'],draws)
        detail={}
        for dist in p.base.DIST:
            mask=np.array([c['dist']==dist for c in cases])
            detail[dist]={'saving':float(1-x['T'][mask].mean()/y['T'][mask].mean()),
                          'quality_loss_pp':float((x['Q'][mask]-y['Q'][mask]).mean()),
                          'hit_loss':float((y['H'][mask]-x['H'][mask]).mean())}
        hit=float((y['H']-x['H']).mean())
        guards=q['estimate']<=limits['q_loss_pp'] and hit<=limits['hit_loss']
        guards=guards and all(v['quality_loss_pp']<=limits['q_loss_pp'] and
                              v['saving']>=-limits['max_family_slowdown'] for v in detail.values())
        signs=sum(v['saving']>0 for v in detail.values())
        saving=1-rate['estimate']
        passed=saving>=threshold and guards and signs>=limits['positive_families']
        if confirmed:
            passed=passed and rate['ci95'][1]<1
        return {'saving':saving,'time_ratio':rate,'quality_loss_pp':q,'hit_loss':hit,
                'positive_families':signs,'per_distribution':detail,'passed':bool(passed)}

    transfers={role:comparison(fast,parent,limits['own_saving']) if fast in values else {'passed':False}
               for role,(parent,fast) in pairs.items()}
    speed={cid:comparison(cid,fixed_speed,limits['global_speed_saving'])
           for cid in ids if cid in values and cid!=fixed_speed}
    ranked=sorted(values,key=lambda c:(scores[c]['T'],scores[c]['Q'],c))
    quality_rank=sorted(values,key=lambda c:(scores[c]['Q'],scores[c]['T'],c))
    return {'measurements':len(rows),'scores':scores,'pair_effects':transfers,'speed_against_f34':speed,
            'speed_rank':ranked,'quality_rank':quality_rank,'api_calls':0}


def run(plan):
    p.search.OUT,p.search.PLAN=OUT,PLAN
    p.segmented.POLICY=PLAN
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    engine=p.base.previous.engine
    engine.source=lambda cid:Path(plan['references'][cid])
    solve,aco=p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models={cid:engine.model(cid) for cid in plan['references']}
    ids=[cid for pair in plan['transfer_pairs'].values() for cid in pair]
    evaluate=p.bind(rescreen.evaluate,OUT=OUT,STATE=STATE)
    with np.load(DATA,allow_pickle=False) as cases:
        verify_implementation(cases,aco,plan)
        meter=Measurements(cases,plan,solve,aco,models)
        screen=assess(*evaluate('screen',meter,plan,ids),plan,False)
        p.write(OUT/'screen_summary.json',screen)
        speed_pick=screen['speed_rank'][0]
        speed_gates=screen['speed_against_f34'].get(speed_pick,{})
        speed_pick=speed_pick if speed_gates.get('passed') else None
        transferred=[role for role,row in screen['pair_effects'].items() if row['passed']]
        open_holdout=bool(speed_pick or len(transferred)>=2)
        decision={'protocol_sha256':p.sha(PLAN),'screen_sha256':p.sha(OUT/'screen_summary.json'),
                  'speed_pick':speed_pick,'transfer_signals':transferred,'holdout':open_holdout,'ids':ids}
        file=OUT/'frozen_holdout.json'
        if file.exists():
            assert p.read(file)==decision
        else:
            p.write(file,decision)
        holdout=None
        if open_holdout:
            print('Opening 24 independent maps for all frozen pair comparisons.',flush=True)
            holdout=assess(*evaluate('holdout',meter,plan,ids),plan,True)
    improvements=[role for role,row in holdout['pair_effects'].items() if row['passed']] if holdout else []
    speed_confirmed=bool(holdout and speed_pick and speed_pick==holdout['speed_rank'][0]
                         and holdout['speed_against_f34'].get(speed_pick,{}).get('passed'))
    if speed_confirmed:
        following='prepare_shared_four_arm_eoh'
    elif len(improvements)>=2:
        following='shared_fallback_and_near_mask_diagnostic'
    else:
        following='retain_controls_analyze_mechanisms'
    p.write(OUT/'summary.json',{'screen':screen,'holdout':holdout,'selection':decision,
                                'confirmed_transfer_roles':improvements,'speed_endpoint_confirmed':speed_confirmed,
                                'next_stage':following,'api_calls':0})
    p.write(STATE,{'status':'completed','stage':'holdout' if holdout else 'screen',
                   'next_stage':following,'api_calls':0})
    print(f'Transfer experiment complete; next stage: {following}.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'verification','api_calls':0})
            plan=prepare()
            print(f'Frozen fallback transfer. Power: {p.segmented.power_status()}',flush=True)
            run(plan)
        except InterruptedError as exc:
            p.write(STATE,{**p.read(STATE),'status':'paused','reason':str(exc)})
            print(f'Paused: {exc}',flush=True)
        except Exception as exc:
            p.write(STATE,{**p.read(STATE),'status':'error','reason':str(exc)})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()