from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_nomination_prospective as old

p, n, np = old.p, old.n, old.np
OUT = old.OUT.with_name('20261214_TSP400_同图六种子稳定性验证')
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
    ids=[n.START,*sorted(p.read(results)['holdout']['comparisons'])]
    assert [cid[:10] for cid in ids[1:]]==['5a644b2b72','9742255442','98805b3967']
    sizes={f'batch{i}':1 for i in range(1,7)}
    maps = p.base.timing.datasets(DATA, sizes, 14926121400)
    with np.load(DATA, allow_pickle=False) as archive:
        hashes = {key: p.base.fingerprint(archive[key]) for key in archive.files}
    fresh = set(hashes.values())
    assert len(fresh) == len(hashes) == 24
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
    rng = random.Random(2636121401)
    for i, cases in enumerate(maps.values()):
        assert Counter(c['dist'] for c in cases) == dict.fromkeys(p.base.DIST, 1)
        rng.shuffle(cases)
        for j, case in enumerate(cases):
            case['coordinate_seed'] = case.pop('seed') + 3000000000
            case['coordinate_sha256'] = hashes[case['id']]
            case['solver_seeds'] = [2636121500 + 100*i + 6*j + k for k in range(6)]

    inputs=[Path(__file__),DATA,old.PLAN,results]
    plan={**source,'maps':maps,'ids':ids,'bootstrap_seed':2636121402,
          'files':{**source['files'],**{str(x):p.sha(x) for x in inputs}},
          'primary':'Per map select minimum mean fast return on first three seeds including timeouts. Ties by ids order. Compare last three against reference and fixed 5a644b2b72. Positive lower 95% bound against both for evidence. Report 10% practical speed and fast guards vs reference separately.',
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
        cases=[{**c,'solver_seeds':c['solver_seeds'][:3] if stage=='select' else c['solver_seeds'][3:]} for c in batch]
        p.write(STATE,dict(status='running',stage=stage,completed_batches=i,api_calls=0))
        records=meter.evaluate(OUT/stage,cases,plan['ids'],configs,3*i+int(stage=='test'))
        group=p.pilot.metric_rows(records,{c['id']:c for c in cases})
        for row,raw in zip(group,(r for items in records.values() for r in items)):
            assert not row['failure'] and row['candidate']==raw['identity']['candidate']
            row['return_seconds']=raw['result']['seconds']
            row['rounds']=len(raw['result']['trace'])
        assert len(group)==48
        rows.extend(group)
        print(stage,i+1,len(rows),flush=True)
    assert len(rows)==288
    p.runner.csv_atomic(OUT/stage/'per_seed.csv',rows)
    return rows


def vectors(rows,cases,ids):
    keys={(r['map'],r['candidate'],r['seed']) for r in rows}
    assert len(keys)==288
    def avg(case,cid):
        subset=[r for r in rows if r['map']==case['id'] and r['candidate']==cid]
        assert len(subset)==3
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
        train=vectors(measure('select',meter,plan),cases,ids)
        winners=train[:,:,0].argmin(1)
        receipt={'protocol_sha256':p.sha(PLAN),'picks':{c['id']:ids[j] for c,j in zip(cases,winners)},
                 'selection_sha256':p.sha(OUT/'select'/'per_seed.csv')}
        path=OUT/'frozen.json'
        if path.exists():
            assert p.read(path)==receipt
        else:
            p.write(path,receipt)
        test=vectors(measure('test',meter,plan),cases,ids)
    draws=p.base.bootstrap(cases,plan)
    def contrast(a,b):
        ratio=p.runner.stats(a[:,0],draws,b[:,0])
        return dict(saving=1-ratio['estimate'],ci95=[1-v for v in reversed(ratio['ci95'])],
                    hit_loss_pp=float(100*(b[:,1]-a[:,1]).mean()),quality_loss_pp=float((a[:,2]-b[:,2]).mean()))
    chosen=test[np.arange(24),winners]
    comparisons={cid:contrast(test[:,j],test[:,0]) for j,cid in enumerate(ids)}
    splits={}
    for dist in p.base.DIST:
        mask=[c['dist']==dist for c in cases]
        splits[dist]={cid:float(1-test[mask,j,0].mean()/test[mask,0,0].mean()) for j,cid in enumerate(ids)}
    result=dict(protocol_sha256=p.sha(PLAN),test_sha256=p.sha(OUT/'test'/'per_seed.csv'),
                selections=dict(Counter(receipt['picks'].values())),fixed_vs_ref=comparisons,
                selection_gain=contrast(train[np.arange(24),winners],train[:,0]),
                vs_ref=contrast(chosen,test[:,0]),vs_fixed=contrast(chosen,test[:,1]),
                repeat_wins=int((test[:,:,0].argmin(1)==winners).sum()),by_dist=splits,api_calls=0)
    p.write(OUT/'summary.json',result)
    p.write(STATE,dict(status='completed',measurements=576,api_calls=0))


if __name__=='__main__':
    p.bind(n.prior.prior.base.prior.quality.main,OUT=OUT,STATE=STATE,prepare=prepare,run=run)()
