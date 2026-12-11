"""Profile cached construction and compare selection implementations with identical behaviour."""
import hashlib
import msvcrt
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from torch.distributions import Categorical
import c_early_repair_speed_diagnostic as previous

p = previous.p
torch = p.torch
OUT = previous.OUT.with_name('20261208_构造选点开销_零API诊断')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
DESIGN = Path(__file__).with_name('实验流程设计_构造选点开销零API诊断_20261208.txt')
MODES = {'flat_index_select':(True,False), 'inplace_normalize':(False,True),
         'combined_selection':(True,True)}
stop = p.bind(p.stop,OUT=OUT)


def selection_moves(flat_index, inline_normalize):
    class SelectionMoves(p.overhead.FastNearMoves):
        def pick_move(self, prev, mask, require_prob):
            near = self.move_neighbors.index_select(0, prev)
            valid = mask.gather(1, near)
            edges = self.edge_indices.index_select(0, prev)
            pheromone = self.pheromone.flatten()
            if flat_index:
                weights = pheromone.index_select(0, edges.reshape(-1)).reshape_as(edges)
            else:
                weights = pheromone[edges]
            weights *= self.local_heuristic.index_select(0, prev)
            weights *= valid
            no_near = valid.amax(dim=1)==0
            weights[:,0].masked_fill_(no_near,1)
            if require_prob:
                distribution = Categorical(weights)
                selection = distribution.sample()
                log_probs = distribution.log_prob(selection)
            else:
                sums = weights.sum(-1,keepdim=True)
                probabilities = weights.div_(sums) if inline_normalize else weights / sums
                selection = torch.multinomial(probabilities,1,replacement=True).squeeze(1)
                log_probs = None
            actions = near.gather(1,selection[:,None]).squeeze(1)
            fallback = torch.where(no_near)[0]
            if fallback.numel():
                # Call the original ACO fallback using the same rows and order.
                other, other_probs = super(p.overhead.FastNearMoves,self).pick_move(
                    prev[fallback],mask[fallback],require_prob)
                actions[fallback] = other
                if require_prob:
                    log_probs[fallback] = other_probs
            self.fallback_moves += fallback.numel()
            self.total_moves += len(prev)
            return actions,log_probs
    return SelectionMoves


def bind_moves(moves):
    return p.bind(p.overhead.trajectory,FastNearMoves=moves)


def measured_variant(mode):
    return bind_moves(selection_moves(*mode))


TIMED = {name:measured_variant(mode) for name,mode in MODES.items()}


def trajectory(points,seed,spec,aco,ref,plan,fixed=None):
    solve = TIMED.get(spec.get('selection_mode'),p.trajectory)
    return solve(points,seed,spec,aco,ref,plan,fixed=fixed)


class Measurements(previous.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block,trajectory=trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    prior=p.read(previous.PLAN)
    p.base.timing.verify(prior)
    assert p.read(previous.STATE)['status']=='completed'
    sizes={'diagnostic1':1,**{f'screen{i}':1 for i in range(1,4)},**{f'holdout{i}':1 for i in range(1,7)}}
    maps=p.base.timing.datasets(DATA,sizes,10226120800)
    with np.load(DATA,allow_pickle=False) as archive:
        hashes={cid:p.base.fingerprint(archive[cid]) for cid in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==len(hashes)==40
    paths={x.resolve() for x in OUT.parent.rglob('*.npz')}
    paths.update(x.resolve() for x in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(paths-{DATA.resolve()}):
        with np.load(path,allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    points=archive[cid]
                except ValueError:
                    continue
                if points.shape[-2:]==(400,2) and points.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in fresh for row in points.reshape(-1,400,2)),path
    rng=random.Random(2196120801)
    for batch,cases in enumerate(maps.values()):
        assert sorted(c['dist'] for c in cases)==sorted(p.base.DIST)
        rng.shuffle(cases)
        for pos,case in enumerate(cases):
            case['coordinate_seed']=case.pop('seed')+3000000000
            case['coordinate_sha256']=hashes[case['id']]
            case['solver_seeds']=[2196120900+100*batch+2*pos+k for k in range(2)]
    speed=prior['rescreen_controls']['speed']
    original=prior['configs'][speed]
    assert original['implementation']=='cached_near' and not original.get('refine_at')
    configs={**prior['configs'],**{name:{**original,'selection_mode':name} for name in MODES}}
    files=[Path(__file__),DESIGN,DATA,previous.PLAN,previous.OUT/'summary.json']
    plan={**prior,'files':{**prior['files'],**{str(f):p.sha(f) for f in files}},
          'maps':maps,'configs':configs,'diagnostic_variants':list(MODES),
          'bootstrap_seed':2196120812,'api_calls':0}
    p.write(PLAN,plan)
    return plan


def profile(points,seed,spec,aco,ref,plan):
    counts={'pick_calls':0,'pick_seconds':0.}

    class ProfileMoves(p.overhead.FastNearMoves):
        def pick_move(self, prev, mask, require_prob):
            start=time.perf_counter()
            outcome=super().pick_move(prev,mask,require_prob)
            counts['pick_seconds']+=time.perf_counter()-start
            counts['pick_calls']+=1
            return outcome

    run=bind_moves(ProfileMoves)(points,seed,spec,aco,ref,plan,fixed=24)
    assert not run['algorithm_error'] and len(run['trace'])==24
    return {**counts,'solver_seconds':run['seconds'],'NN_table_seconds':run['neighbor_table_seconds'],
            'fallback_moves':run['fallback_moves'],'total_moves':run['total_moves']}


def verify_and_profile(archive,aco,plan):
    path=OUT/'fixed_iteration_checks.json'
    if path.exists():
        assert p.read(path)['protocol_sha256']==p.sha(PLAN)
        return
    original=plan['rescreen_controls']['speed']
    ids=[original,*MODES]
    view={original:p.overhead.FastNearMoves,
          **{name:selection_moves(*mode) for name,mode in MODES.items()}}
    checks=[]
    for case in plan['maps']['diagnostic1']:
        points=archive[case['id']]
        assert p.base.fingerprint(points)==case['coordinate_sha256']
        for seed in case['solver_seeds']:
            stop()
            ref={'baseline':1.,'target':0.}
            previous_run=None
            for cid in ids:
                # An action digest is collected only for fixed-iteration acceptance.
                digest=hashlib.sha256()
                calls=0
                class AuditMoves(view[cid]):
                    def pick_move(self,prev,mask,require_prob):
                        nonlocal calls
                        action,probs=super().pick_move(prev,mask,require_prob)
                        digest.update(action.numpy().tobytes())
                        calls+=1
                        return action,probs
                run=bind_moves(AuditMoves)(points,seed,plan['configs'][cid],aco,ref,plan,fixed=24)
                assert not run['algorithm_error'] and len(run['trace'])==24
                stable={k:p.overhead.without_times(run[k]) for k in ('trace','events','repairs')}
                stable.update({k:run[k] for k in ('routes','fallback_moves','total_moves')})
                stable['move_sha256']=digest.hexdigest()
                assert calls>0 and 0<run['fallback_moves']<run['total_moves']
                if previous_run is None:
                    previous_run=stable
                else:
                    assert stable==previous_run,(case['id'],seed,cid)
            stop()
            observations=profile(points,seed,plan['configs'][original],aco,ref,plan)
            checks.append({'map':case['id'],'distribution':case['dist'],'seed':seed,
                           'matching_actions_routes_and_pheromone':True,'baseline_profile':observations})
    p.write(path,{'protocol_sha256':p.sha(PLAN),'pairs':checks,
                  'profile_pick_fraction':sum(r['baseline_profile']['pick_seconds'] for r in checks)/
                      sum(r['baseline_profile']['solver_seconds'] for r in checks)})
    print('Identical ant moves and trajectories confirmed; baseline selection profiling saved.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'preparation','api_calls':0})
            plan=prepare()
            print(f'Frozen selection experiment. Power: {p.segmented.power_status()}',flush=True)

            # Its nested dispatch to the shared evaluator needs this run's stage directory.
            stage_evaluator=p.bind(previous.previous.evaluate, OUT=OUT, STATE=STATE)

            # Rebind the earlier experiment's state and trajectory while keeping its promotion logic.
            stats=p.bind(previous.evaluate,OUT=OUT,
                         p=p,PLAN=PLAN,STATE=STATE,
                         previous=SimpleNamespace(evaluate=stage_evaluator,
                                                             summarize=previous.previous.summarize))
            execute=p.bind(previous.run,OUT=OUT,PLAN=PLAN,STATE=STATE,DATA=DATA,stop=stop,
                           fixed_checks=verify_and_profile,Measurements=Measurements,
                           evaluate=stats,freeze=p.bind(previous.freeze,OUT=OUT))
            execute(plan)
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