"""Phase 5: structural diversity of fast TSP400 solvers, zero API."""
from pathlib import Path
import sys
import random
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_distribution_validation as old

p,n,np=old.p,old.n,old.np
OUT=old.OUT.with_name('20261215_TSP400_阶段五结构互补验证')
PLAN,DATA,STATE=(OUT/name for name in ('protocol.json','cases.npz','state.json'))
stop=p.bind(p.stop,OUT=OUT)
original=n.fused.fused_moves()
variants=('density','boundary','axis','adaptive_ants','stagnation')


def trajectory(points,seed,spec,aco,ref,plan,fixed=None):
    variant=spec.get('structure')
    class Moves(original):
        def cache_near(self,distances,amount):
            super().cache_near(distances,amount)
            self.stale=0
            if variant in ('adaptive_ants','stagnation'):
                return
            neighbors=self.move_neighbors.numpy()
            lengths=np.take_along_axis(distances,neighbors,axis=1)
            if variant=='density':
                # Use a local tenth-neighbor scale to soften the search radius.
                radius=np.partition(lengths,9,axis=1)[:,9:10]
                factor=1/(1+0.35*(lengths/np.maximum(radius,1e-8))**2)
            elif variant=='boundary':
                # Penalize jumps across the largest relative gap in the near list.
                sorted_d=np.sort(lengths,axis=1)
                ratios=sorted_d[:,6:]/np.maximum(sorted_d[:,5:-1],1e-8)
                edge=ratios.argmax(1)+5
                bound=sorted_d[np.arange(len(points)),edge,None]
                factor=np.where((ratios.max(1,keepdims=True)>1.18)&(lengths>bound),0.22,1.)
            elif variant=='axis':
                eig,basis=np.linalg.eigh(np.cov(points.T))
                projection=points@basis[:,-1]
                cosine=(projection[neighbors]-projection[:,None])/np.maximum(lengths,1e-8)
                factor=1+0.8*(1-eig[0]/eig[1])*np.clip(cosine**2,0,1)
            else:
                raise ValueError(variant)
            self.local_heuristic.mul_(p.torch.from_numpy(factor.astype(np.float32)))

        def run(self,iterations):
            if variant=='adaptive_ants':
                self.n_ants=24 if self.stale>=2 else 12
            elif variant=='stagnation' and self.stale>=3:
                self.pheromone.lerp_(self.pheromone.mean().expand_as(self.pheromone),0.45)
                self.stale=0
            previous=float(self.lowest_cost)
            cost=super().run(iterations)
            self.stale=0 if float(cost)<previous else self.stale+1
            return cost

    # Fused kernel writes one row per ant. Allocate at the maximum capacity
    # and bind views of the same buffers before each adaptive round.
    if variant=='adaptive_ants':
        class Adaptive(Moves):
            def cache_near(self,distances,amount):
                self.n_ants=24
                super().cache_near(distances,amount)
                self.buffers=self._fused_near,self._fused_weights,self._fused_no_near

            def run(self,iterations):
                count=24 if self.stale>=2 else 12
                self._fused_near,self._fused_weights,self._fused_no_near=(a[:count] for a in self.buffers)
                return super().run(iterations)
        moves=Adaptive
    else:
        moves=Moves if variant else original
    n.fused.move_class=moves
    try:
        return n.prior.prior.trajectory(points,seed,spec,aco,ref,plan,fixed=fixed)
    finally:
        n.fused.move_class=original


class Measurements(n.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=old.prepare()
    anchor=source['ids'][1]
    assert anchor.startswith('5a644b2b72')
    ids=[anchor,*variants]
    configs={**source['configs'],**{v:{**source['configs'][anchor],'structure':v} for v in variants}}
    sizes={f'{stage}{i:02}':1 for stage,count in [('screen',6),('holdout',8)] for i in range(count)}
    maps=p.base.timing.datasets(DATA,sizes,15326121500)
    with np.load(DATA) as archive:
        hashes={key:p.base.fingerprint(archive[key]) for key in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==56
    history=set(OUT.parent.rglob('*.npz'))|set((p.runner.HERE/'runs').rglob('*.npz'))
    for path in history-{DATA}:
        with np.load(path,allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points=archive[key]
                except ValueError:
                    continue
                if points.shape[-2:]==(400,2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1,400,2))
    rng=random.Random(2676121501)
    for i,(name,batch) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in batch)==dict.fromkeys(p.base.DIST,1)
        rng.shuffle(batch)
        for j,c in enumerate(batch):
            c['coordinate_seed']=c.pop('seed')+3000000000
            c['coordinate_sha256']=hashes[c['id']]
            c['solver_seeds']=[2676121800+100*i+10*j+k for k in range(3 if name.startswith('screen') else 4)]
    files=[Path(__file__),old.PLAN,DATA]
    plan={**source,'ids':ids,'configs':configs,'maps':maps,'bootstrap_seed':2676121502,
          'files':{**source['files'],**{str(f):p.sha(f) for f in files}},
          'routing':'Fastest eligible per distribution on screen including reference. Freeze before holdout.',
          'primary':'Known classes with 2.77 ms proxy cost per solve if mixed. Beat all six fixed configurations on paired 95% speed intervals and fast guards. Report uncharged separately.',
          'secondary':'Descriptive subgroup gains and 10% practical speed vs 5a644b2b72. Fast only.',
          'checked_historical_archives':len(history)-1,'api_calls':0}
    p.write(PLAN,plan)
    return plan


def measure(stage,meter,plan):
    ids=plan['ids']
    configs={cid:{**plan['configs'][cid],'return_mode':'fast'} for cid in ids}
    rows=[]
    cases=[]
    for name,batch in plan['maps'].items():
        if not name.startswith(stage):
            continue
        stop()
        p.write(STATE,dict(status='running',stage=stage,completed_batches=len(cases)//4,api_calls=0))
        records=meter.evaluate(OUT/stage,batch,ids,configs,len(cases)//4)
        group=p.pilot.metric_rows(records,{c['id']:c for c in batch})
        for row,raw in zip(group,(r for items in records.values() for r in items)):
            assert not row['failure'] and row['candidate']==raw['identity']['candidate']
            result=raw['result']
            row['return_seconds']=result['seconds']
            row['rounds']=len(result['trace'])
            route=result['routes'][result['events'][-1]['route_key']]
            assert sorted(route)==list(range(400))
        rows.extend(group)
        cases.extend(batch)
        print(name,len(rows),flush=True)
    assert len(rows)==(432 if stage=='screen' else 768)
    p.runner.csv_atomic(OUT/stage/'per_seed.csv',rows)
    grouped={(r['map'],r['candidate'],r['seed']):r for r in rows}
    values=np.array([[[np.mean([grouped[c['id'],cid,k][metric] for k in c['solver_seeds']])
                       for metric in ('return_seconds','H','Q')] for cid in ids] for c in cases])
    assert len(grouped)==len(rows) and np.isfinite(values).all()
    return cases,values


def select(cases,values,plan):
    picks={}
    gates=plan['pair_gates']
    for dist in p.base.DIST:
        a=values[[c['dist']==dist for c in cases]].mean(0)
        diff=a-a[0]
        valid=(diff[:,1]*100>=-gates['fast_hit_loss_pp'])&(diff[:,2]<=gates['fast_quality_loss_pp'])
        picks[dist]=plan['ids'][np.argmin(np.where(valid,a[:,0],np.inf))]
    return picks


def analyze(cases,values,plan,picks):
    ids=plan['ids']
    gates=plan['pair_gates']
    draws=p.base.bootstrap(cases,plan)
    routed=values[np.arange(len(cases)),[ids.index(picks[c['dist']]) for c in cases]]
    charged=routed.copy()
    if len(set(picks.values()))>1:
        charged[:,0]+=.00277
    def comparisons(a):
        return {cid:old.compare(a,values[:,j],draws,gates) for j,cid in enumerate(ids)}
    versus=comparisons(charged)
    splits={}
    rng=np.random.default_rng(plan['bootstrap_seed'])
    for dist in p.base.DIST:
        group=values[[c['dist']==dist for c in cases]]
        sub=rng.integers(len(group),size=(plan['bootstrap_draws'],len(group)))
        splits[dist]={cid:old.compare(group[:,j],group[:,0],sub,gates) for j,cid in enumerate(ids)}
    return dict(by_dist=splits,seconds=dict(zip(ids,values[:,:,0].mean(0).tolist())),
                fixed_vs_anchor={cid:old.compare(values[:,j],values[:,0],draws,gates) for j,cid in enumerate(ids)},
                routing= picks,charged_seconds=float(charged[:,0].mean()),charged_vs_fixed=versus,
                raw_vs_fixed=comparisons(routed),supported=all(r['ci95'][0]>0 and r['fast_guards'] for r in versus.values()))


def run(plan):
    p.search.OUT,p.search.PLAN=OUT,PLAN
    p.segmented.POLICY=PLAN
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    n.fused.move_class=original
    engine=p.base.previous.engine
    engine.source=lambda cid:Path(plan['references'][cid])
    solve,aco=p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models={cid:engine.model(cid) for cid in plan['references']}
    with np.load(DATA,allow_pickle=False) as archive:
        meter=Measurements(archive,plan,solve,aco,models)
        cases,values=measure('screen',meter,plan)
        picks=select(cases,values,plan)
        freeze=dict(protocol_sha256=p.sha(PLAN),screen_sha256=p.sha(OUT/'screen'/'per_seed.csv'),picks=picks)
        if (OUT/'frozen.json').exists():
            assert p.read(OUT/'frozen.json')==freeze
        else:
            p.write(OUT/'frozen.json',freeze)
        print(picks,flush=True)
        result=analyze(*measure('holdout',meter,plan),plan,picks)
    p.write(OUT/'summary.json',dict(**result,freeze=freeze,holdout_sha256=p.sha(OUT/'holdout'/'per_seed.csv'),api_calls=0))
    p.write(STATE,dict(status='completed',measurements=1200,api_calls=0))


if __name__=='__main__':
    p.bind(n.prior.prior.base.prior.quality.main,OUT=OUT,STATE=STATE,prepare=prepare,run=run)()
