"""5C: map-level complementarity and transfer across solver seeds, historical only."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
out=root/'20261215_TSP400_阶段5C互补性诊断'
out.mkdir(exist_ok=True)
folders={'5':'阶段五结构互补验证','5A':'阶段5A密度双档独立复验','5B':'阶段5B密度结构互补'}
features=['r1','r10','r40','cv1','cv10','cv40','axis_ratio']
seen=set()
source_files={}
predictions=[]
results=[]
correlations=[]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify(path,expected):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual==expected,path
    source_files[str(path)]=actual


def geometry(points):
    x,y=points.T
    d2=(x[:,None]-x)**2+(y[:,None]-y)**2
    near=np.sqrt(np.partition(d2,[1,10,40],axis=1)[:,[1,10,40]])
    eig=np.linalg.eigvalsh(np.cov(points.T))
    return np.r_[near.mean(0),near.std(0)/near.mean(0),eig[0]/eig[1]]


def load(stage,part):
    folder=root/('20261215_TSP400_'+folders[stage])
    plan=read(folder/'protocol.json')
    report=read(folder/'summary.json')
    receipt=report.get('freeze',report)
    assert read(folder/'state.json')['status']=='completed'
    verify(folder/'protocol.json',receipt['protocol_sha256'])
    verify(folder/'cases.npz',plan['files'][str(folder/'cases.npz')])
    path=folder/part/'per_seed.csv'
    verify(path,receipt['screen_sha256'] if part=='screen' else report.get('csv_sha256',report.get('holdout_sha256')))
    cases=[m for k,batch in plan['maps'].items() if k.startswith(part) for m in batch]
    records={}
    with path.open(encoding='utf-8-sig') as file:
        for r in csv.DictReader(file):
            key=(r['map'],r['candidate'],int(r['seed']),r.get('mode','fast'))
            assert key not in records and r['failure']=='False'
            records[key]=r
    candidates=sorted(set(k[1] for k in records))
    data=[]
    with np.load(folder/'cases.npz') as archive:
        for case in cases:
            points=archive[case['id']]
            digest=hashlib.sha256(points.astype('<f8').tobytes()).hexdigest()
            assert digest==case['coordinate_sha256'] and digest not in seen
            seen.add(digest)
            row=dict(stage=stage,part=part,name=case['id'],dist=case['dist'],x=geometry(points),scores={})
            for cid in candidates:
                values=[]
                for seed in case['solver_seeds']:
                    a=records.pop((case['id'],cid,seed,'fast'))
                    assert a['dist']==case['dist']
                    b=records.pop((case['id'],cid,seed,'quality')) if stage!='5' else None
                    values.append([float(a['return_seconds']),float(a['H']),float(a['Q']),float(b['Q']) if b else np.nan])
                row['scores'][cid]=np.array(values)
            data.append(row)
    assert not records
    return data


def bootstrap(test):
    rng=np.random.default_rng(2716121503)
    groups=sorted(set((r['stage'],r['part'],r['dist']) for r in test))
    bins=[[i for i,r in enumerate(test) if (r['stage'],r['part'],r['dist'])==g] for g in groups]
    return np.hstack([rng.choice(b,(10000,len(b))) for b in bins])


def evaluate(label,train,test,ids,metric):
    raw=[np.array([m['scores'][cid] for cid in ids]) for m in test]
    scores=np.array([a.mean(1) for a in raw])
    val=scores[:,:,metric]
    best=val.mean(0).argmin()
    index=np.arange(len(test))
    draws=bootstrap(test)
    def gain(a,b):
        return 100*(1-a/b) if metric==0 else b-a
    def record(method,chosen):
        a=chosen[:,metric]
        b=val[:,best]
        ci=np.percentile(gain(a[draws].mean(1),b[draws].mean(1)),[2.5,97.5])
        results.append(dict(pool=label,maps=len(test),metric='speed_pct' if metric==0 else 'quality_pp',
            method=method,best_fixed=ids[best],gain_vs_best=gain(a.mean(),b.mean()),low=ci[0],high=ci[1],
            gain_vs_density=gain(a.mean(),val[:,0].mean()),hit_loss_vs_density_pp=100*(scores[:,0,1]-chosen[:,1]).mean() if metric==0 else '',
            fast_gap_loss_vs_density_pp=(chosen[:,2]-scores[:,0,2]).mean() if metric==0 else ''))
    dist=np.array([m['dist'] for m in test])
    def apply(method,picks):
        record(method,scores[index,picks])
        for i,m in enumerate(test):
            predictions.append(dict(pool=label,metric=metric,method=method,map=m['name'],distribution=m['dist'],choice=ids[picks[i]]))
    apply('oracle_map',val.argmin(1))
    apply('oracle_distribution',[val[dist==t].mean(0).argmin() for t in dist])
    transfer=[]
    for a in raw:
        # Rotate the held-out seed. Never score the choice on a selection seed.
        winners=(a[:,:,metric].sum(1)[:,None]-a[:,:,metric]).argmin(0)
        transfer.append(a[winners,np.arange(a.shape[1])].mean(0))
    record('other_seeds',np.array(transfer))
    if not train:
        return
    x=np.array([m['x'] for m in train])
    z=np.array([m['x'] for m in test])
    costs=np.array([[m['scores'][cid][:,metric].mean() for cid in ids] for m in train])
    train_dist=np.array([m['dist'] for m in train])
    apply('train_fixed',np.full(len(test),costs.mean(0).argmin()))
    apply('known_dist',[costs[train_dist==t].mean(0).argmin() for t in dist])
    distances=np.linalg.norm((z[:,None]-x)/x.std(0),axis=2)
    apply('knn7',costs[distances.argsort(1)[:,:7]].mean(1).argmin(1))
    for j,cid in enumerate(ids[1:],1):
        for k,name in enumerate(features):
            correlations.append(dict(pool=label,metric=metric,candidate=cid,feature=name,
                train_r=np.corrcoef(x[:,k],costs[:,0]-costs[:,j])[0,1],
                test_r=np.corrcoef(z[:,k],val[:,0]-val[:,j])[0,1]))


def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


a,b=load('5','screen'),load('5','holdout')
c=load('5A','holdout')
e,f=load('5B','screen'),load('5B','confirm')
assert [len(group) for group in (a,b,c,e,f)]==[24,32,48,24,48]
anchor=next(k for k in c[0]['scores'] if k.startswith('5a644'))
common=['density',anchor]
evaluate('common',[],a+b+c+e+f,common,0)
evaluate('5',a,b,common+sorted(set(b[0]['scores'])-set(common)),0)
evaluate('5B',e,f,common+['density_axis'],0)
evaluate('5B',e,f,common+['density_axis','density_polish'],3)
evaluate('5B_screen',[],e,common+['density_axis','density_boundary','density_schedule','density_width'],0)
save('metrics.csv',results)
save('predictions.csv',predictions)
save('feature_correlations.csv',correlations)
(out/'audit.json').write_text(json.dumps(dict(maps=len(seen),inputs=source_files,api_calls=0,solver_calls=0,
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),ensure_ascii=False,indent=2),encoding='utf8')
for row in results:
    print(row['pool'],row['metric'],row['method'],row['best_fixed'][:10],*[round(row[k],4) for k in ('gain_vs_best','low','high','gain_vs_density')])
