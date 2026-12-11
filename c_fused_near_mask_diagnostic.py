"""Check one-pass near-weight assembly with the verified common fallback."""
from pathlib import Path
from types import SimpleNamespace
import ctypes
import hashlib
import msvcrt
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import c_fallback_transfer as transfer

p=transfer.p
torch=p.torch
OUT=transfer.OUT.with_name('20261208_共用回退后的近邻权重合并')
PLAN, DATA, STATE = (OUT/name for name in ('protocol.json','cases.npz','state.json'))
DLL=OUT/'near_weights_x64.dll'
SOURCE=Path(__file__).with_name('c_near_weights_kernel.c')
stop=p.bind(p.stop,OUT=OUT)
move_class=None


def fused_moves():
    library=ctypes.CDLL(str(DLL))
    call=library.roco_near_weights
    addr=ctypes.c_void_p
    call.argtypes=[addr,addr,addr,addr,addr,ctypes.c_int,ctypes.c_int,ctypes.c_int,addr,addr,addr]
    call.restype=None

    class FusedMoves(p.overhead.FastNearMoves):
        def cache_near(self, distances, amount):
            super().cache_near(distances,amount)
            assert self.pheromone.dtype==self.local_heuristic.dtype==torch.float32
            assert self.pheromone.is_contiguous() and self.local_heuristic.is_contiguous()
            assert self.move_neighbors.dtype==torch.int64 and self.move_neighbors.is_contiguous()
            self._fused_local=self.local_heuristic.data_ptr()
            self._fused_table=self.move_neighbors.data_ptr()
            shape=(self.n_ants,amount)
            self._fused_near=torch.empty(shape,dtype=torch.int64)
            self._fused_weights=torch.empty(shape,dtype=torch.float32)
            self._fused_no_near=torch.empty(self.n_ants,dtype=torch.bool)
            self._fused_out=(self._fused_near.data_ptr(),self._fused_weights.data_ptr(),self._fused_no_near.data_ptr())

        def pick_move(self,prev,mask,require_prob):
            if (require_prob or mask.dtype!=torch.float32 or not mask.is_contiguous()
                    or mask.shape!=(self.n_ants,self.problem_size)
                    or prev.dtype!=torch.int64 or not prev.is_contiguous() or prev.shape!=(self.n_ants,)):
                return super().pick_move(prev,mask,require_prob)
            call(self.pheromone.data_ptr(),self._fused_local,self._fused_table,prev.data_ptr(),mask.data_ptr(),
                 self.n_ants,self.problem_size,self._fused_near.shape[1],*self._fused_out)
            weights=self._fused_weights
            probs=weights/weights.sum(-1,keepdim=True)
            selected=torch.multinomial(probs,1,replacement=True).squeeze(1)
            actions=self._fused_near.gather(1,selected[:,None]).squeeze(1)
            fallback=torch.where(self._fused_no_near)[0]
            if fallback.numel():
                other,_=super(p.overhead.FastNearMoves,self).pick_move(prev[fallback],mask[fallback],False)
                actions[fallback]=other
            self.fallback_moves+=fallback.numel()
            self.total_moves+=len(prev)
            return actions,None

    return FusedMoves


def get_trajectory(moves):
    near=p.bind(p.overhead.trajectory,FastNearMoves=moves)
    return p.bind(p.previous.trajectory,overhead=SimpleNamespace(FastNearMoves=moves,trajectory=near))


def trajectory(points,seed,spec,aco,ref,plan,fixed=None):
    if not spec.get('fused_near'):
        return transfer.prior.trajectory(points,seed,spec,aco,ref,plan,fixed=fixed)
    fast_aco=transfer.prior.fallback_solver(aco,spec['fallback_mode'])
    return get_trajectory(move_class)(points,seed,spec,fast_aco,ref,plan,fixed=fixed)


class Measurements(transfer.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=p.read(transfer.PLAN)
    result=p.read(transfer.OUT/'summary.json')
    p.base.timing.verify(source)
    assert p.read(transfer.STATE)['status']=='completed'
    assert result['next_stage']=='shared_fallback_and_near_mask_diagnostic'
    seed=10326120800
    parts=p.base.timing.datasets(DATA,{'diagnostic1':1},seed)
    maps=parts['diagnostic1']
    with np.load(DATA,allow_pickle=False) as archive:
        hashes={c['id']:p.base.fingerprint(archive[c['id']]) for c in maps}
    history=set(hashes.values())
    assert len(history)==4
    paths={x.resolve() for x in OUT.parent.rglob('*.npz')}
    for path in sorted(paths-{DATA.resolve()}):
        with np.load(path,allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    array=archive[cid]
                except ValueError:
                    continue
                if array.shape[-2:]==(400,2) and array.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in history for row in array.reshape(-1,400,2)),path
    for i,c in enumerate(maps):
        c['coordinate_seed']=c.pop('seed')+3000000000
        c['coordinate_sha256']=hashes[c['id']]
        c['solver_seeds']=[2226120900+2*i+k for k in range(2)]
    old=source['transfer_pairs']
    pairs={role:[fast,f'{role}_fused_near'] for role,(_,fast) in old.items()}
    configs={**source['configs'],**{fused:{**source['configs'][fast],'fused_near':True}
                                    for fast,fused in pairs.values()}}
    locked=(Path(__file__),SOURCE,DLL,DATA,transfer.PLAN,transfer.OUT/'summary.json')
    plan={**source,'files':{**source['files'],**{str(x):p.sha(x) for x in locked}},
          'maps':parts,'configs':configs,'transfer_pairs':pairs,'bootstrap_seed':2226120800,'api_calls':0}
    p.write(PLAN,plan)
    return plan


def validate(archive,aco,plan):
    checks=[]
    fast_aco=transfer.prior.fallback_solver(aco,'fallback_combined')
    for case in plan['maps']['diagnostic1']:
        for seed in case['solver_seeds']:
            for original,variant in plan['transfer_pairs'].values():
                results=[]
                for cid in (original,variant):
                    stop()
                    moves=move_class if cid==variant else p.overhead.FastNearMoves
                    digest=hashlib.sha256()
                    class Audit(moves):
                        def pick_move(self,prev,mask,require_prob):
                            action,probs=super().pick_move(prev,mask,require_prob)
                            digest.update(action.numpy().tobytes())
                            return action,probs
                    record=get_trajectory(Audit)(archive[case['id']],seed,plan['configs'][cid],fast_aco,
                                                  {'baseline':1.,'target':0.},plan,fixed=24)
                    assert len(record['trace'])==24 and not record['algorithm_error']
                    results.append(({k:p.overhead.without_times(record[k]) for k in ('trace','events','repairs')},
                                     record['routes'],record['fallback_moves'],digest.hexdigest()))
                assert results[0]==results[1],(case['id'],seed,original)
                checks.append({'map':case['id'],'seed':seed,'original':original,'fused':variant,'equal':True})
    p.write(OUT/'fixed_iteration_checks.json',{'pairs':checks,'protocol_sha256':p.sha(PLAN)})
    print('Fused kernel preserves fixed-iteration behaviour for all three parents.',flush=True)


def run(plan):
    global move_class
    move_class=fused_moves()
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
    with np.load(DATA,allow_pickle=False) as archive:
        validate(archive,aco,plan)
        meter=Measurements(archive,plan,solve,aco,models)
        ids=[cid for pair in plan['transfer_pairs'].values() for cid in pair]
        evaluate=p.bind(transfer.rescreen.evaluate,OUT=OUT,STATE=STATE)
        rows,cases=evaluate('diagnostic',meter,plan,ids)
    outcome=transfer.assess(rows,cases,plan,False)
    outcome['speed_against_accelerated_f34']=outcome.pop('speed_against_f34')
    p.write(OUT/'summary.json',outcome)
    p.write(STATE,{'status':'completed','stage':'diagnostic','measurements':len(rows),'api_calls':0})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'verification','api_calls':0})
            run(prepare())
        except InterruptedError as exc:
            p.write(STATE,{'status':'paused','reason':str(exc),'api_calls':0})
            print(f'Paused: {exc}',flush=True)
        except Exception as exc:
            p.write(STATE,{'status':'error','reason':str(exc),'api_calls':0})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()