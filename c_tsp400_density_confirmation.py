from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_structural_roles as prior

p,n,np=prior.p,prior.n,prior.np
original=prior.original
OUT=prior.OUT.with_name('20261215_TSP400_阶段5A密度双档独立复验')
PLAN,DATA,STATE=(OUT/name for name in ('protocol.json','cases.npz','state.json'))
stop=p.bind(p.stop,OUT=OUT)


class Measurements(n.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=prior.trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=prior.prepare()
    report=prior.OUT/'summary.json'
    assert p.read(report)['freeze']['protocol_sha256']==p.sha(prior.PLAN)
    ids=source['ids'][:2]
    anchor,candidate=ids
    assert anchor.startswith('5a644b2b72') and candidate=='density'
    assert source['configs'][candidate]==dict(source['configs'][anchor],structure='density')
    sizes={f'holdout{i:02}':1 for i in range(12)}
    maps=p.base.timing.datasets(DATA,sizes,15526121500)
    with np.load(DATA) as archive:
        hashes={key:p.base.fingerprint(archive[key]) for key in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==48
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
    rng=random.Random(2696121501)
    for i,(name,batch) in enumerate(maps.items()):
        assert Counter(c['dist'] for c in batch)==dict.fromkeys(p.base.DIST,1)
        rng.shuffle(batch)
        for j,c in enumerate(batch):
            c['coordinate_seed']=c.pop('seed')+3000000000
            c['coordinate_sha256']=hashes[c['id']]
            c['solver_seeds']=[2696121800+100*i+10*j+k for k in range(4)]

    files=[Path(__file__),prior.PLAN,report,DATA]
    plan={**source,'maps':maps,'ids':ids,'bootstrap_seed':2696121502,
          'files':{**source['files'],**{str(f):p.sha(f) for f in files}},
          'primary':'Density vs 5a644b2b72. Mean fast saving >=10%, positive paired map bootstrap lower bound, fast guards and two-second loss upper bound <=0.10 pp.',
          'secondary':'Separate time through first round, later round count and mean interval, and residual return cost. Include timeouts.',
          'checked_historical_archives':len(history)-1,'api_calls':0}
    plan.pop('routing',None)
    p.write(PLAN,plan)
    return plan


def measure(meter,plan):
    configs={f'{cid}_{mode}':dict(plan['configs'][cid],return_mode=mode)
             for cid in plan['ids'] for mode in ('fast','quality')}
    rows=[]
    for index,(name,batch) in enumerate(plan['maps'].items()):
        stop()
        p.write(STATE,dict(status='running',stage='holdout',completed_batches=index,api_calls=0))
        records=meter.evaluate(OUT/'holdout',batch,list(configs),configs,index)
        group=p.pilot.metric_rows(records,{c['id']:c for c in batch})
        for row,raw in zip(group,(r for items in records.values() for r in items)):
            assert not row['failure'] and row['candidate']==raw['identity']['candidate']
            result=raw['result']
            trace=result['trace']
            assert trace and result['returned']==result['snapshots']['2s']
            cid,mode=row['candidate'].rsplit('_',1)
            hit=result['hit_event']
            row.update(candidate=cid,mode=mode,return_seconds=result['seconds'],
                       hit_iteration=hit['iteration'] if hit else None,rounds=len(trace),
                       first_seconds=trace[0]['seconds'],between_seconds=trace[-1]['seconds']-trace[0]['seconds'],
                       tail_seconds=result['seconds']-trace[-1]['seconds'])
        assert len(group)==64
        rows.extend(group)
        print(name,len(rows),flush=True)
    p.runner.csv_atomic(OUT/'holdout'/'per_seed.csv',rows)
    return rows


def analyze(rows,plan):
    cases=sum(plan['maps'].values(),[])
    keyed={(r['map'],r['seed'],r['mode'],r['candidate']):r for r in rows}
    assert len(keyed)==len(rows)==768
    diagnostics={}
    vectors=[]
    for cid in plan['ids']:
        def matrix(mode,key):
            return np.array([[keyed[c['id'],seed,mode,cid][key] for seed in c['solver_seeds']] for c in cases])
        vectors.append(np.array([matrix(mode,key).mean(axis=1) for mode,key in
                        [('fast','return_seconds'),('fast','H'),('fast','Q'),('quality','Q')]]).T)
        counts=matrix('fast','rounds')-1
        hits=[r['hit_iteration'] for r in rows if r['candidate']==cid and r['mode']=='fast' and r['hit_iteration'] is not None]
        diagnostics[cid]=dict(seconds=float(matrix('fast','return_seconds').mean()),hits=len(hits),
            mean_hit_iteration=float(np.mean(hits)) if hits else None,
            first=float(matrix('fast','first_seconds').mean()),remaining_rounds=float(counts.mean()),
            period=float(matrix('fast','between_seconds').sum()/counts.sum()),
            tail=float(matrix('fast','tail_seconds').mean()))
    b,a=vectors
    draws=p.base.bootstrap(cases,plan)
    gates=plan['pair_gates']
    speed=prior.old.compare(a,b,draws,gates)
    loss=p.runner.stats(a[:,3]-b[:,3],draws)
    passed=speed['fast_guards'] and speed['saving']>=gates['speed_saving'] and speed['ci95'][0]>0
    retained=loss['ci95'][1]<=gates['two_second_loss_upper_pp']
    first,second=diagnostics.values()
    breakdown={k:first[k]-second[k] for k in ('first','tail')}
    breakdown['round_count']=(first['remaining_rounds']-second['remaining_rounds'])*(first['period']+second['period'])/2
    breakdown['round_period']=(first['period']-second['period'])*(first['remaining_rounds']+second['remaining_rounds'])/2
    assert np.isclose(sum(breakdown.values()),first['seconds']-second['seconds'])
    return dict(diagnostics=diagnostics,seconds_saved=breakdown,fast=speed,two_second_loss_pp=loss,
                speed_passed=bool(passed),quality_retained=bool(retained),promotion_supported=bool(passed and retained))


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
        rows=measure(meter,plan)
    result=analyze(rows,plan)
    p.write(OUT/'summary.json',dict(**result,protocol_sha256=p.sha(PLAN),csv_sha256=p.sha(OUT/'holdout'/'per_seed.csv'),api_calls=0))
    p.write(STATE,dict(status='completed',measurements=len(rows),api_calls=0))


if __name__=='__main__':
    p.bind(n.prior.prior.base.prior.quality.main,OUT=OUT,STATE=STATE,prepare=prepare,run=run)()
