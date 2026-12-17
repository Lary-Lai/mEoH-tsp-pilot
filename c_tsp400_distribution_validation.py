from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_six_seed as old

p, n, np = old.p, old.n, old.np
OUT = old.OUT.with_name('20261214_TSP400_地图分布专精独立验证')
PLAN, DATA, STATE = (OUT/name for name in ('protocol.json','cases.npz','state.json'))
stop = p.bind(p.stop, OUT=OUT)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=old.prepare()
    results=old.OUT/'summary.json'
    assert p.read(results)['protocol_sha256']==p.sha(old.PLAN)
    ids=source['ids'][:3]
    assert [cid[:10] for cid in ids[1:]]==['5a644b2b72','9742255442']
    sizes={f'batch{i}':1 for i in range(1,17)}
    maps = p.base.timing.datasets(DATA, sizes, 15126121400)
    with np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 64
    history = {path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    checked = sorted(history - {DATA.resolve()})
    for path in checked:
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    points = archive[key]
                except ValueError:
                    continue
                if points.shape[-2:] == (400, 2) and points.dtype.kind in 'fiu':
                    assert all(p.base.fingerprint(row) not in fresh for row in points.reshape(-1, 400, 2)), path
    rng = random.Random(2656121401)
    for i, cases in enumerate(maps.values()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2656121500 + 100*i + 6*j + k for k in range(6)]

    inputs=[Path(__file__),DATA,old.PLAN,results,Path(old.__file__)]
    plan={**source,'maps':maps,'ids':ids,'bootstrap_seed':2656121402,
          'files':{**source['files'],**{str(x):p.sha(x) for x in inputs}},
          'routing':{'uniform':ids[0],'cluster5':ids[0],'cluster3':ids[1],'anisotropic':ids[2]},
          'primary':'Known distribution routing versus all three fixed policies on identical maps and seeds. Require positive lower paired 95% speed bounds and fast guards vs each. Separately report 10% saving vs reference. No classifier overhead or two-second evaluation.',
          'secondary':'Compare the two designated specialists with reference on their target distributions. Aggregate seeds per map before resampling.',
          'checked_historical_archives':len(checked),'api_calls':0}
    for key in ('paired_repetitions','nomination'):
        plan.pop(key,None)
    p.write(PLAN,plan)
    return plan


class Measurements(n.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block, trajectory=n.prior.prior.trajectory, stopped=stop)


def measure(stage, meter, plan):
    configs={cid:{**plan['configs'][cid],'return_mode':'fast'} for cid in plan['ids']}
    rows=[]
    for i,batch in enumerate(plan['maps'].values()):
        stop()
        cases=batch
        p.write(STATE,dict(status='running',stage=stage,completed_batches=i,api_calls=0))
        records=meter.evaluate(OUT/stage,cases,plan['ids'],configs,i)
        group=p.pilot.metric_rows(records,{c['id']:c for c in cases})
        for row,raw in zip(group,(r for items in records.values() for r in items)):
            assert not row['failure'] and row['candidate']==raw['identity']['candidate']
            row['return_seconds']=raw['result']['seconds']
            row['rounds']=len(raw['result']['trace'])
        assert len(group)==72
        rows.extend(group)
        print(stage,i+1,len(rows),flush=True)
    assert len(rows)==1152
    p.runner.csv_atomic(OUT/stage/'per_seed.csv',rows)
    return rows


def vectors(rows,cases,ids):
    keys={(r['map'],r['candidate'],r['seed']) for r in rows}
    assert len(keys)==1152
    def avg(case,cid):
        subset=[r for r in rows if r['map']==case['id'] and r['candidate']==cid]
        assert {r['seed'] for r in subset}==set(case['solver_seeds'])
        return [np.mean([r[k] for r in subset]) for k in ('return_seconds','H','Q')]
    return np.array([[avg(c,cid) for cid in ids] for c in cases])


def run(plan):
    p.search.OUT, p.search.PLAN = OUT, PLAN
    p.segmented.POLICY = PLAN
    stop()
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    n.fused.move_class = n.fused.fused_moves()
    engine = p.base.previous.engine
    engine.source = lambda cid: Path(plan['references'][cid])
    solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models = {cid: engine.model(cid) for cid in plan['references']}

    cases=[c for batch in plan['maps'].values() for c in batch]
    ids=plan['ids']
    with np.load(DATA,allow_pickle=False) as archive:
        meter=Measurements(archive,plan,solve,aco,models)

        rows=measure('fast',meter,plan)
    values=vectors(rows,cases,ids)
    result=analyze(values,cases,plan)
    result.update(protocol_sha256=p.sha(PLAN),csv_sha256=p.sha(OUT/'fast'/'per_seed.csv'),api_calls=0)
    p.write(OUT/'summary.json',result)
    p.write(STATE,dict(status='completed',measurements=len(rows),api_calls=0))


def compare(a,b,draws,gates):
    def interval(samples):
        return np.percentile(samples,[2.5,97.5]).tolist()

    times=a[:,0]
    savings=1-times[draws].mean(1)/b[:,0][draws].mean(1)
    loss=a[:,2]-b[:,2]
    miss=100*(b[:,1]-a[:,1])
    return dict(saving=float(1-times.mean()/b[:,0].mean()),ci95=interval(savings),
                hit_loss_pp=float(miss.mean()),hit_loss_ci95=interval(miss[draws].mean(1)),
                quality_loss_pp=float(loss.mean()),quality_loss_ci95=interval(loss[draws].mean(1)),
                fast_guards=bool(miss.mean()<=gates['fast_hit_loss_pp'] and loss.mean()<=gates['fast_quality_loss_pp']),
                faster_maps=int((times<b[:,0]).sum()))


def analyze(values,cases,plan):
    ids=plan['ids']
    assert values.shape==(64,3,3) and np.isfinite(values).all()
    draws=p.base.bootstrap(cases,plan)
    gates=plan['pair_gates']
    routed=values[np.arange(len(cases)),[ids.index(plan['routing'][c['dist']]) for c in cases]]
    methods={cid:values[:,j] for j,cid in enumerate(ids)}
    methods['routed']=routed
    totals={cid:dict(seconds=float(a[:,0].mean()),hits=round(float(a[:,1].sum()*6))) for cid,a in methods.items()}
    comparisons={cid:compare(routed,methods[cid],draws,gates) for cid in ids}
    fixed={cid:compare(methods[cid],methods[ids[0]],draws,gates) for cid in ids[1:]}
    rng=np.random.default_rng(plan['bootstrap_seed']+1)
    splits={}
    for dist in p.base.DIST:
        use=np.array([c['dist']==dist for c in cases])
        assert use.sum()==16
        sub=rng.integers(0,16,(plan['bootstrap_draws'],16))
        splits[dist]={cid:compare(methods[cid][use],methods[ids[0]][use],sub,gates) for cid in ids[1:]}
    return dict(totals=totals,routed_vs_fixed=comparisons,fixed_vs_reference=fixed,
                by_distribution_vs_reference=splits,
                supported=all(r['ci95'][0]>0 and r['fast_guards'] for r in comparisons.values()),
                practical_vs_reference=comparisons[ids[0]]['saving']>=gates['speed_saving'])


if __name__=='__main__':
    p.bind(n.prior.prior.base.prior.quality.main,OUT=OUT,STATE=STATE,prepare=prepare,run=run)()
