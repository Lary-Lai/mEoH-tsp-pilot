from pathlib import Path
import sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6fa import h,b,g,c,read,save,table,np,digest,gain,fixed
from scipy.stats import spearmanr
root=c.base;out=root/'20261216_阶段7A独立质量与组合净收益';out.mkdir(exist_ok=True)
f=root/'20261216_阶段6HG3联合分析与冻结'/'C8_reference_v1'
roles=read(f/'manifest.json')['roles'];policy=read(f/'policy.json')
for fn,info in read(f/'manifest.json')['files'].items():assert digest(f/fn)==info['sha256']
ids=[v['id'] for v in csv.DictReader((h.out/'lineage.csv').open(encoding='utf-8-sig'))]
cfg=read(h.out/'freeze.json')['configs']
def sig(n):return json.dumps(cfg[n],sort_keys=True)
for n in roles:assert cfg[n]==read(f/'roles_and_router.json')['configs'][n]
groups={}
for n in ids:groups.setdefault(sig(n),[]).append(n)
names=[v[0] for k,v in groups.items() if k not in set(map(sig,roles))]
assert len(ids)==81 and len(groups)==70 and len(names)==66
fixed(out/'plan.json',dict(script=digest(Path(__file__)),api=0,reference=digest(f/'manifest.json'),source=digest(h.out/'freeze.json'),design='Historical dev only. First occurrence per exact config, retain 4 original C8 IDs for baseline and exclude equivalents. Q vs full R0. Primary C adds one to C8, secondary swaps R2. All pay full serial cutoff, ties favor incumbent in role order. 42 maps one paired seed each. No shared initialization or early stop in idealized replay. Two 21-map block cross-check, not independent confirmation.'))
maps=b.maps_for('dev',2);events={};cache=[]
with np.load(b.out/'cases.npz') as archive:
 for i,(k,x) in enumerate(maps.items()):
    assert np.array_equal(x,archive[k]);seed=601000000+i*40000
    for n in ids:
        v=read(h.out/'search'/f'{k}_{seed}_{n}.json')
        assert v['seed']==seed and v['selected']==n and v.get('key',v.get('map'))==k
        ev=v['events'];assert max(t for t,l in ev)<=1.25 and abs(min(l for t,l in ev)-v['length'])<1e-7
        assert sorted(v['route'])==list(range(len(x)))
        y=x[v['route']];assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
        events[k,n]=ev
assert len(events)==3402
def val(k,n,t):return min((l for stamp,l in events[k,n] if stamp*1000<=t),default=np.inf)
def route(k,p,t):
    w=min(p,key=lambda n:val(k,n,t));v=val(k,w,1250-(len(p)-1)*t);assert np.isfinite(v)
    return w,v
rows=[['map','seed','size','id','Q','add','swap','picked_add','picked_swap','base','add_length','swap_length','baseline_after_extra_time','first_valid']]
for i,(k,x) in enumerate(maps.items()):
    pool,t,_=policy[str(len(x))];p=[roles[int(j)] for j in pool]
    w,base=route(k,p,t);short=val(k,w,1250-len(p)*t)
    for n in names:
        a,l=route(k,p+[n],t);s,u=route(k,[v for v in p if v!=roles[2]]+[n],t)
        rec=[gain(val(k,n,1250),val(k,roles[0],1250)),gain(l,base),gain(u,base),int(n==a),int(n==s),gain(short,base)]
        cache.append(rec);rows.append([k,601000000+i*40000,len(x),n,*rec[:5],base,l,u,short,int(np.isfinite(val(k,n,t)))])
table(out/'maps.csv',rows)
X=np.array(cache).reshape(42,len(names),6);avg=X.mean(0)
def front(v):
    return [i for i,u in enumerate(v) if not np.any((v>=u).all(1)&(v>u).any(1))]
summary={'cost_only':avg[0,5],'missing':sum(1-v[-1] for v in rows[1:])}
scores=[['id','Q','add','swap','selected_add','selected_swap','front_add','front_swap','equivalent_ids']]
flags=[]
for j,mode in [(1,'add'),(2,'swap')]:
    y=avg[:,[0,j]];F=front(y);flags.append(F)
    checks=[]
    for train,test in [(X[:21],X[21:]),(X[21:],X[:21])]:
        a,b1=train.mean(0),test.mean(0);q=a[:,0].argmax();p=a[:,j].argmax()
        checks.append([names[q],names[p],b1[q,j],b1[p,j]])
    summary[mode]=dict(rho=spearmanr(y[:,0],y[:,1]).statistic,positive=int(sum(y[:,1]>0)),never=int(sum(avg[:,j+2]==0)),front=[[names[i],*y[i]] for i in F],Q=names[y[:,0].argmax()],C=names[y[:,1].argmax()],checks=checks)
for i,n in enumerate(names):scores.append([n,*avg[i,:3],*X[:,i,3:5].sum(0),i in flags[0],i in flags[1],'|'.join(groups[sig(n)])])
table(out/'scores.csv',scores);save(out/'summary.json',summary);print(summary)
