"""Profile near weights and test identical full-neighborhood fallback implementations."""
from collections import Counter
import hashlib
import msvcrt
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from torch.distributions import Categorical
import c_constructor_pick_breakdown as breakdown

selection, repair = breakdown.earlier, breakdown.earlier.previous
p = breakdown.p
torch = p.torch
OUT = breakdown.OUT.with_name('20261208_近邻权重细分与远邻回退优化')
PLAN, DATA, STATE = (OUT/name for name in ('protocol.json','cases.npz','state.json'))
MODES = {'fallback_skip_unit_power':(True,False),
         'fallback_direct_sample':(False,True),
         'fallback_combined':(True,True)}
WEIGHT_PARTS=('lookup','multiplication','masking','normalization')
stop=p.bind(p.stop,OUT=OUT)


def fallback_solver(aco, mode):
    skip_power,direct = MODES[mode]

    class FallbackACO(aco):
        def pick_move(self,prev,mask,require_prob):
            if require_prob or self.alpha!=1 or self.beta!=1:
                return super().pick_move(prev,mask,require_prob)
            pheromone=self.pheromone[prev]
            heuristic=self.heuristic[prev]
            if not skip_power:
                pheromone=pheromone**self.alpha
                heuristic=heuristic**self.beta
            weights=pheromone*heuristic*mask
            if direct:
                probabilities=weights/weights.sum(-1,keepdim=True)
                return torch.multinomial(probabilities,1,replacement=True).squeeze(1),None
            return Categorical(weights).sample(),None
    return FallbackACO


def trajectory(points,seed,spec,aco,ref,plan,fixed=None):
    mode=spec.get('fallback_mode')
    solver=fallback_solver(aco,mode) if mode else aco
    return p.trajectory(points,seed,spec,solver,ref,plan,fixed=fixed)


class Measurements(repair.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    pick_plan=p.read(selection.PLAN)
    repair_plan=p.read(repair.PLAN)
    for module in (selection,repair):
        state=p.read(module.STATE)
        assert state['status']=='completed' and state['stage']=='diagnostic'
        assert not (module.OUT/'screen').exists() and not (module.OUT/'holdout').exists()
    for plan in (pick_plan,repair_plan):
        p.base.timing.verify(plan)
    schedule=[('diagnostic1',selection,pick_plan,'screen1')]
    schedule.extend((f'screen{i}',repair,repair_plan,f'screen{i}') for i in range(1,4))
    schedule.extend((f'holdout{i}',selection,pick_plan,f'holdout{i}') for i in range(1,7))
    maps,coordinates,seen={}, {}, set()
    for stage,module,plan,source in schedule:
        cases=[]
        with np.load(module.DATA,allow_pickle=False) as archive:
            for case in plan['maps'][source]:
                xy=archive[case['id']]
                digest=p.base.fingerprint(xy)
                assert digest==case['coordinate_sha256'] and digest not in seen
                seen.add(digest)
                name=f'{stage}_{case["dist"]}'
                coordinates[name]=xy
                cases.append({**case,'id':name,'reserved_origin':str(module.DATA),'reserved_case':case['id']})
        assert len(cases)==4
        maps[stage]=cases
    assert len(seen)==40
    np.savez_compressed(DATA,**coordinates)
    speed=pick_plan['rescreen_controls']['speed']
    original=pick_plan['configs'][speed]
    files=[Path(__file__),DATA,selection.PLAN,selection.OUT/'summary.json',
           repair.PLAN,repair.OUT/'summary.json',breakdown.OUT/'summary.json',
           Path(__file__).with_name('实验流程设计_近邻权重细分与远邻回退优化_20261208.txt')]
    plan={**pick_plan,'files':{**pick_plan['files'],**{str(f):p.sha(f) for f in files}},
          'maps':maps,'diagnostic_variants':list(MODES),
          'configs':{**pick_plan['configs'],**{m:{**original,'fallback_mode':m} for m in MODES}},
          'bootstrap_seed':2206120812,'api_calls':0}
    p.write(PLAN,plan)
    return plan


def profiled(points,seed,spec,aco,ref,plan,measure):
    h=hashlib.sha256()
    totals=Counter()
    clock=time.perf_counter_ns

    class AuditMoves(p.overhead.FastNearMoves):
        def pick_move(self,prev,mask,require_prob):
            assert not require_prob
            if not measure:
                actions,probs=super().pick_move(prev,mask,require_prob)
                h.update(actions.numpy().tobytes())
                return actions,probs
            start=clock()
            near=self.move_neighbors.index_select(0,prev)
            valid=mask.gather(1,near)
            weights=self.pheromone.flatten()[self.edge_indices.index_select(0,prev)]
            cached=self.local_heuristic.index_select(0,prev)
            looked_up=clock()
            weights*=cached
            multiplied=clock()
            weights*=valid
            no_near=valid.amax(dim=1)==0
            weights[:,0].masked_fill_(no_near,1)
            masked=clock()
            probabilities=weights/weights.sum(-1,keepdim=True)
            normalized=clock()
            chosen=torch.multinomial(probabilities,1,replacement=True).squeeze(1)
            actions=near.gather(1,chosen[:,None]).squeeze(1)
            fallback=torch.where(no_near)[0]
            count=fallback.numel()
            if count:
                fallback_begin=clock()
                other,_=super(p.overhead.FastNearMoves,self).pick_move(prev[fallback],mask[fallback],False)
                actions[fallback]=other
                fallback_elapsed=clock()-fallback_begin
                totals['fallback_ns']+=fallback_elapsed
                totals['fallback_calls']+=1
            self.fallback_moves+=count
            self.total_moves+=len(prev)
            totals['lookup']+=looked_up-start
            totals['multiplication']+=multiplied-looked_up
            totals['masking']+=masked-multiplied
            totals['normalization']+=normalized-masked
            totals['calls']+=1
            h.update(actions.numpy().tobytes())
            return actions,None

    mode=spec.get('fallback_mode')
    solver=fallback_solver(aco,mode) if mode else aco
    run=selection.bind_moves(AuditMoves)(points,seed,spec,solver,ref,plan,fixed=24)
    outcome={key:p.overhead.without_times(run[key]) for key in ('trace','events','repairs')}
    outcome.update({key:run[key] for key in ('routes','fallback_moves','total_moves','algorithm_error')})
    assert run['algorithm_error'] is None and len(run['trace'])==24
    return outcome,h.hexdigest(),dict(totals)


def fixed_checks(archive,aco,plan):
    path=OUT/'fixed_iteration_checks.json'
    if path.exists():
        assert p.read(path)['protocol_sha256']==p.sha(PLAN)
        return
    original=plan['rescreen_controls']['speed']
    ids=[original,*MODES]
    results=[]
    for i,case in enumerate(plan['maps']['diagnostic1']):
        points=archive[case['id']]
        assert p.base.fingerprint(points)==case['coordinate_sha256']
        for j,seed in enumerate(case['solver_seeds']):
            stop()
            ref={'baseline':1.,'target':0.}
            baseline,digest,_=profiled(points,seed,plan['configs'][original],aco,ref,plan,False)
            shift=(2*i+j)%len(ids)
            order=ids[shift:]+ids[:shift]
            prof={}
            for cid in order:
                stop()
                trial,choices,stats=profiled(points,seed,plan['configs'][cid],aco,ref,plan,True)
                assert trial==baseline and choices==digest,(case['id'],seed,cid)
                assert stats['fallback_calls']>0
                prof[cid]=stats
            results.append({'map':case['id'],'distribution':case['dist'],'seed':seed,
                            'same_actions_routes_and_pheromone':True,'counters':prof})
    weights={k:sum(r['counters'][original][k] for r in results) for k in WEIGHT_PARTS}
    total=sum(weights.values())
    all_picks=sum(r['counters'][original]['calls'] for r in results)
    summaries={}
    for cid in ids:
        timers=[r['counters'][cid] for r in results]
        calls=sum(t['fallback_calls'] for t in timers)
        summaries[cid]={'conditional_fallback_microseconds':sum(t['fallback_ns'] for t in timers)/calls/1000,
                        'fallback_calls':calls}
    p.write(path,{'protocol_sha256':p.sha(PLAN),'pairs':results,
                  'weight_fraction':{k:v/total for k,v in weights.items()},
                  'weight_microseconds_per_pick':{k:v/all_picks/1000 for k,v in weights.items()},
                  'fallback_profile':summaries})
    print('Fixed-iteration parity passed; weight and per-fallback profiles saved.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'preparation','api_calls':0})
            plan=prepare()
            print(f'Frozen fallback experiment. Power: {p.segmented.power_status()}',flush=True)
            shared=SimpleNamespace(evaluate=p.bind(repair.previous.evaluate,OUT=OUT,STATE=STATE),
                                   summarize=repair.previous.summarize)
            evaluate=p.bind(repair.evaluate,OUT=OUT,previous=shared)
            run=p.bind(repair.run,OUT=OUT,PLAN=PLAN,STATE=STATE,DATA=DATA,stop=stop,
                       fixed_checks=fixed_checks,Measurements=Measurements,evaluate=evaluate,
                       freeze=p.bind(repair.freeze,OUT=OUT))
            run(plan)
        except InterruptedError as e:
            p.write(STATE,{**p.read(STATE),'status':'paused','reason':str(e)})
            print(f'Paused: {e}',flush=True)
        except Exception as e:
            p.write(STATE,{**p.read(STATE),'status':'error','reason':str(e)})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()