"""Frozen coordinate-only classification and small portfolio evolution on prior EoH outputs."""
from pathlib import Path
import csv
import sys
import time
from itertools import product

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_distribution_validation as trial

p, np = trial.p, trial.np
src = trial.old.old.OUT
out = trial.OUT.with_name('20261215_TSP400_自动路由与组合搜索')
out.mkdir(exist_ok=True)
plan = p.read(trial.PLAN)
ids = plan['ids']
types = sorted(plan['routing'])
frozen = out/'frozen.json'


def features(points):
    x,y = points.T
    d2 = (x[:,None]-x)**2+(y[:,None]-y)**2
    near = np.sqrt(np.partition(d2,[1,10,40],axis=1)[:,[1,10,40]])
    eig = np.linalg.eigvalsh(np.cov(points.T))
    return np.r_[near.mean(0),near.std(0)/near.mean(0),eig[0]/eig[1]]


def predict(points, model):
    distance = np.sum(((model['x']-features(points))/model['scale'])**2,axis=1)
    nearest = np.argsort(distance)[:7]
    return int(np.bincount(model['y'][nearest],minlength=4).argmax())


def aggregate(files,cases,seeds):
    records = {}
    for file in files:
        with file.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('mode','fast')!='fast' or row['candidate'] not in ids:
                    continue
                key = row['map'],row['candidate'],int(row['seed'])
                assert key not in records and row['failure']=='False'
                records[key] = [float(row[k]) for k in ('return_seconds','H','Q')]
    result = np.array([[[records.pop((c['id'],cid,k)) for k in c['solver_seeds']]
                        for cid in ids] for c in cases])
    assert not records and result.shape==(len(cases),3,seeds,3)
    return result.mean(2)


def training():
    source = p.read(src/'protocol.json')
    cases = [c for name,batch in source['maps'].items() if name.startswith('pair') for c in batch]
    files = sorted(src.glob('pair*/per_seed.csv'))
    for file in files:
        pair,panel=file.parent.name.split('_',1)
        assert p.sha(file)==p.read(src/(pair+'_frozen.json'))['panels_sha256'][panel]
    assert p.sha(src/'cases.npz')==source['files'][str(src/'cases.npz')]
    assert len(cases)==96 and all(plan['configs'][cid]==source['configs'][cid] for cid in ids)
    with np.load(src/'cases.npz') as archive:
        x=np.array([features(archive[c['id']]) for c in cases])
    y=np.array([types.index(c['dist']) for c in cases])
    folds=np.array([int(c['id'][4]) for c in cases])
    return cases,x,y,folds,aggregate(files,cases,2)


def model(x,y):
    return dict(x=x,y=y,scale=x.std(0))


def freeze():
    assert not (trial.OUT/'summary.json').exists()
    cases,x,y,folds,values=training()
    pred=np.zeros(len(cases),dtype=int)
    with np.load(src/'cases.npz') as archive:
        for i in range(1,5):
            train=folds!=i
            fitted=model(x[train],y[train])
            for k in np.where(~train)[0]:
                pred[k]=predict(archive[cases[k]['id']],fitted)
    base=tuple(ids.index(plan['routing'][t]) for t in types)
    policies={}
    def evaluate(policy,generation):
        if policy in policies:
            return
        times=values[np.arange(len(y)),np.array(policy)[pred]]
        diff=times-values[:,0]
        policies[policy]=dict(generation=generation,policy=list(policy),seconds=float(times[:,0].mean()),
                              loss=float(diff[:,2].mean()),miss=float(-100*diff[:,1].mean()),
                              gains=[float(1-times[folds==i,0].mean()/values[folds==i,0,0].mean()) for i in range(1,5)])
    for policy in [base,*[(j,)*4 for j in range(3)]]:
        evaluate(policy,0)
    def front():
        pool=[k for k,v in policies.items() if v['miss']<=5]
        def dominates(a,b):
            u,v=policies[a],policies[b]
            return u['seconds']<=v['seconds'] and u['loss']<=v['loss'] and (u['seconds'],u['loss'])!=(v['seconds'],v['loss'])
        return [k for k in pool if not any(dominates(h,k) for h in pool)]
    for generation in range(1,4):
        parents=front()
        for k in parents:
            for i,j in product(range(4),range(3)):
                evaluate(k[:i]+(j,)+k[i+1:],generation)
        for a,b in product(parents,repeat=2):
            evaluate(a[:2]+b[2:],generation)
    eligible=[k for k in front() if policies[k]['loss']<=.25]
    winner=min(eligible,key=lambda k:(policies[k]['seconds'],policies[k]['loss'],k))
    receipt=dict(protocol_sha256=p.sha(trial.PLAN),source_sha256=p.sha(src/'protocol.json'),
                 script_sha256=p.sha(__file__),ids=ids,types=types,base=list(base),winner=list(winner),
                 policies=list(policies.values()),front=[list(k) for k in front()],accuracy=float((pred==y).mean()),
                 rule='Seven nearest training maps by standardized geometry. 4-fold predictions on 96 historical maps for search. Three mutation/crossover rounds. Minimize fast return time and fast gap, choose fastest Pareto policy under original fast guards. Include fixed policies. Compare both frozen rules with every fixed solver, charging median of 5 classification calls per solve. No new LLM calls.',
                 api_calls=0)
    if frozen.exists():
        assert p.read(frozen)==receipt
    else:
        p.write(frozen,receipt)
    print(types,base,winner,len(policies),len(front()),receipt['accuracy'])
    print(policies[winner])


def test():
    receipt=p.read(frozen)
    assert receipt['script_sha256']==p.sha(__file__) and receipt['protocol_sha256']==p.sha(trial.PLAN)
    assert p.read(trial.STATE)['status']=='completed'
    summary=p.read(trial.OUT/'summary.json')
    file=trial.OUT/'fast'/'per_seed.csv'
    assert p.sha(file)==summary['csv_sha256'] and summary['protocol_sha256']==p.sha(trial.PLAN)
    assert frozen.stat().st_mtime<file.stat().st_mtime
    train,x,y,_,_=training()
    fitted=model(x,y)
    cases=sum(plan['maps'].values(),[])
    assert not set(c['coordinate_sha256'] for c in cases).intersection(c['coordinate_sha256'] for c in train)
    values=aggregate([file],cases,6)
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    pred=[]
    costs=[]
    with np.load(trial.DATA) as archive:
        for c in cases:
            points=archive[c['id']]
            assert p.base.fingerprint(points)==c['coordinate_sha256']
            timings=[]
            for repeat in range(5):
                start=time.perf_counter()
                label=predict(points,fitted)
                timings.append(time.perf_counter()-start)
            pred.append(label)
            costs.append(float(np.median(timings)))
    truth=np.array([types.index(c['dist']) for c in cases])
    draws=p.base.bootstrap(cases,plan)
    result=dict(api_calls=0,correct=int((truth==pred).sum()),classes=types,mean_ms=1000*np.mean(costs),
                confusion=[[int(sum((truth==i)&(np.array(pred)==j))) for j in range(4)] for i in range(4)])
    for label in ('base','winner'):
        policy=np.array(receipt[label])
        picks=policy[pred]
        routed=values[np.arange(len(cases)),picks].copy()
        if len(set(policy))>1:
            routed[:,0]+=costs
        contrasts={cid:trial.compare(routed,values[:,j],draws,plan['pair_gates']) for j,cid in enumerate(ids)}
        result[label]=dict(policy=policy.tolist(),seconds=float(routed[:,0].mean()),vs_fixed=contrasts,
                           supported=all(r['ci95'][0]>0 and r['fast_guards'] for r in contrasts.values()))
    p.runner.csv_atomic(out/'predictions.csv',[dict(map=c['id'],truth=c['dist'],prediction=types[pred[i]],
        seconds=costs[i],base=ids[receipt['base'][pred[i]]],winner=ids[receipt['winner'][pred[i]]]) for i,c in enumerate(cases)])
    p.write(out/'summary.json',result)
    print(result)


if __name__=='__main__':
    {'freeze':freeze,'test':test}[sys.argv[1]]()
