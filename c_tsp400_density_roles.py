from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_density_confirmation as previous

prior=previous.prior
p,n,np=previous.p,previous.n,previous.np
original=previous.original
OUT=previous.OUT.with_name('20261215_TSP400_阶段5B密度结构互补')
PLAN,DATA,STATE=(OUT/name for name in ('protocol.json','cases.npz','state.json'))
stop=p.bind(p.stop,OUT=OUT)
variants=('density_boundary','density_axis','density_width','density_schedule','density_polish')


def trajectory(points,seed,spec,aco,ref,plan,fixed=None):
    variant=spec.get('variant')
    if variant is None or variant=='density_polish':
        return prior.trajectory(points,seed,spec,aco,ref,plan,fixed=fixed)

    class ExtraMoves(original):
        def cache_near(self,distances,amount):
            if variant=='density_width':
                # A broad spread of local scales triggers a wider candidate list.
                radii=np.partition(distances,9,axis=1)[:,9]
                amount=48 if np.std(radii)/np.mean(radii)>.35 else 32
            super().cache_near(distances,amount)
            if variant=='density_width':
                return
            if variant=='density_schedule':
                self.start_weights=self.local_heuristic.clone()
                self.iteration=0
                return
            neighbors=self.move_neighbors.numpy()
            lengths=np.take_along_axis(distances,neighbors,axis=1)
            if variant=='density_boundary':
                ordered=np.sort(lengths,axis=1)
                ratios=ordered[:,6:]/np.maximum(ordered[:,5:-1],1e-8)
                limit=ordered[np.arange(len(points)),ratios.argmax(1)+5,None]
                factor=np.where((ratios.max(1,keepdims=True)>1.18)&(lengths>limit),.22,1.)
            elif variant=='density_axis':
                eig,basis=np.linalg.eigh(np.cov(points.T))
                projection=points@basis[:,-1]
                cosine=(projection[neighbors]-projection[:,None])/np.maximum(lengths,1e-8)
                factor=1+.8*(1-eig[0]/eig[1])*np.clip(cosine**2,0,1)
            else:
                raise ValueError(variant)
            self.local_heuristic.mul_(p.torch.from_numpy(factor.astype(np.float32)))

        def run(self,iterations):
            if variant=='density_schedule':
                self.iteration+=1
                if self.iteration==10:
                    self.local_heuristic.lerp_(self.start_weights,.5)
                if self.iteration==20:
                    self.local_heuristic.copy_(self.start_weights)
            return super().run(iterations)

    try:
        # Keep the original density multiplier and fused buffers in place.
        return p.bind(prior.trajectory,original=ExtraMoves)(points,seed,spec,aco,ref,plan,fixed=fixed)
    finally:
        n.fused.move_class=original


class Measurements(n.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=previous.prepare()
    report=previous.OUT/'summary.json'
    assert p.read(report)['protocol_sha256']==p.sha(previous.PLAN) and p.read(report)['promotion_supported']
    ids=[*source['ids'],*variants]
    configs=source['configs'].copy()
    for v in variants:
        configs[v]=dict(configs['density'],variant=v)
    configs['density_polish'].update(refine_at=1.25,late_action='city23')
    sizes={f'{stage}{i:02}':1 for stage,count in [('screen',6),('confirm',12)] for i in range(count)}
    maps=p.base.timing.datasets(DATA,sizes,15726121500)
    with np.load(DATA) as archive:
        hashes={key:p.base.fingerprint(archive[key]) for key in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==72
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
    rng=random.Random(2716121501)
    for i,(name,batch) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in batch)==dict.fromkeys(p.base.DIST,1)
        rng.shuffle(batch)
        for j,c in enumerate(batch):
            c['coordinate_seed']=c.pop('seed')+3000000000
            c['coordinate_sha256']=hashes[c['id']]
            c['solver_seeds']=[2716121800+100*i+10*j+k for k in range(2 if name.startswith('screen') else 3)]


    files=[Path(__file__),previous.PLAN,report,DATA]
    plan={**source,'maps':maps,'ids':ids,'configs':configs,'bootstrap_seed':2716121502,
          'files':{**source['files'],**{str(f):p.sha(f) for f in files}},
          'primary':'Freeze highest speed saving vs density over four distributions and four construction variants with fast guards and <=.10 pp mean 2s loss. Freeze best cluster3 two-second quality gain among five variants. Test only these nominations plus both references on new maps.',
          'secondary':'Speed: >=10%, positive paired lower bound, fast guards, two-second loss upper <=.10 pp. Quality: positive lower bound and >=.10 pp gain for cluster3 repair; separately report .25 pp. Require superiority to both references for a new role. Report subgroup and overall results, no routing claim.',
          'checked_historical_archives':len(history)-1,'api_calls':0}
    p.write(PLAN,plan)
    return plan


def measure(stage,meter,plan,ids):
    configs={f'{cid}_{mode}':dict(plan['configs'][cid],return_mode=mode)
             for cid in ids for mode in ('fast','quality')}
    cases=[]
    rows=[]
    for name,batch in plan['maps'].items():
        if not name.startswith(stage):
            continue
        stop()
        index=len(cases)//4
        p.write(STATE,dict(status='running',stage=stage,completed_batches=index,ids=ids,api_calls=0))
        records=meter.evaluate(OUT/stage,batch,list(configs),configs,index)
        group=p.pilot.metric_rows(records,{c['id']:c for c in batch})
        for row,raw in zip(group,(r for items in records.values() for r in items)):
            result=raw['result']
            assert not row['failure'] and row['candidate']==raw['identity']['candidate']
            assert result['returned']==result['snapshots']['2s']
            cid,mode=row['candidate'].rsplit('_',1)
            row.update(candidate=cid,mode=mode,return_seconds=result['seconds'],rounds=len(result['trace']))
        rows.extend(group)
        cases.extend(batch)
        print(name,len(rows),flush=True)
    p.runner.csv_atomic(OUT/stage/'per_seed.csv',rows)
    lookup={(r['map'],r['candidate'],r['seed'],r['mode']):r for r in rows}
    assert len(lookup)==len(rows)==(48 if stage=='screen' else 144)*2*len(ids)
    fields=[('fast','return_seconds'),('fast','H'),('fast','Q'),('quality','Q'),('quality','return_seconds')]
    values={cid:np.array([[np.mean([lookup[c['id'],cid,k,mode][key] for k in c['solver_seeds']])
                          for mode,key in fields] for c in cases]) for cid in ids}
    assert all(np.isfinite(a).all() for a in values.values())
    return cases,values


def analysis(cases,values,plan):
    result={}
    gates=plan['pair_gates']
    rng=np.random.default_rng(plan['bootstrap_seed'])
    for dist in ['all',*p.base.DIST]:
        use=[c['dist']==dist or dist=='all' for c in cases]
        size=sum(use)
        draws=p.base.bootstrap(cases,plan) if dist=='all' else rng.integers(size,size=(plan['bootstrap_draws'],size))
        result[dist]={}
        for cid,data in values.items():
            a=data[use]
            stats=dict(seconds=float(a[:,0].mean()),quality_seconds=float(a[:,4].mean()),vs={})
            for ref in plan['ids'][:2]:
                b=values[ref][use]
                fast=prior.old.compare(a,b,draws,gates)
                quality=p.runner.stats(b[:,3]-a[:,3],draws)
                stats['vs'][ref]=dict(**fast,quality_gain=quality)
            result[dist][cid]=stats
    return result


def nominate(screen):
    options=[]
    for dist in p.base.DIST:
        for cid in variants[:-1]:
            r=screen[dist][cid]['vs']['density']
            if r['fast_guards'] and r['quality_gain']['estimate']>=-.10 and r['saving']>0:
                options.append((r['saving'],dist,cid))
    speed=max(options,default=(0,None,None))
    quality=max(variants,key=lambda cid:screen['cluster3'][cid]['vs']['density']['quality_gain']['estimate'])
    return dict(speed=speed[2],speed_dist=speed[1],quality=quality)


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
        screen=analysis(*measure('screen',meter,plan,plan['ids']),plan)
        picks=nominate(screen)
        freeze=dict(picks=picks,protocol_sha256=p.sha(PLAN),screen_sha256=p.sha(OUT/'screen'/'per_seed.csv'))
        if (OUT/'frozen.json').exists():
            assert p.read(OUT/'frozen.json')==freeze
        else:
            p.write(OUT/'screen_summary.json',screen)
            p.write(OUT/'frozen.json',freeze)
        print(picks,flush=True)
        finalists=list(dict.fromkeys(cid for cid in [*plan['ids'][:2],picks['quality'],picks['speed']] if cid))
        confirmation=analysis(*measure('confirm',meter,plan,finalists),plan)
    speed_pass=False
    if picks['speed']:
        speed=confirmation[picks['speed_dist']][picks['speed']]['vs']
        speed_pass=all(r['saving']>=.10 and r['ci95'][0]>0 and r['fast_guards']
                       and r['quality_gain']['ci95'][0]>=-.10 for r in speed.values())
    quality=confirmation['cluster3'][picks['quality']]['vs']
    def passes(threshold):
        return all(r['quality_gain']['estimate']>=threshold and r['quality_gain']['ci95'][0]>0 for r in quality.values())
    p.write(OUT/'summary.json',dict(freeze=freeze,confirmation=confirmation,api_calls=0,
            speed_pass=speed_pass,cluster3_repair=passes(.10),quality_pass=passes(.25),
            csv_sha256=p.sha(OUT/'confirm'/'per_seed.csv')))
    p.write(STATE,dict(status='completed',measurements=672+288*len(finalists),api_calls=0))


if __name__=='__main__':
    p.bind(n.prior.prior.base.prior.quality.main,OUT=OUT,STATE=STATE,prepare=prepare,run=run)()
