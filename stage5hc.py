from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage5f_router import base,dest,read,save,digest,features,predict,table,np,csv,time
from scipy.spatial.distance import pdist,cdist
from scipy.cluster.hierarchy import linkage
out=base/'20261215_阶段5H-C逐图性能预测'
out.mkdir(exist_ok=True)
hb=base/'20261215_阶段5H-B规模与特征验证'
g=base/'20261215_阶段5G路由泛化'
arms=['radius','split','bridge']
groups=['G0','G1','G2','G3','G4']
m=read(dest/'model.json')
model=np.array(m['centers']),np.array(m['scale'])
def compact(x):
    y=x-x.mean(0);eig=np.linalg.eigvalsh(y.T@y)
    r=np.linalg.norm(y,axis=1);lo,hi=np.quantile(r,[.1,.9])
    d=linkage(pdist(x),method='single')[:,2]
    return np.array([eig[0]/eig[1],r.std()/r.mean(),lo/hi,np.log(d[-1]/d[-6]),np.log(d[-2]/d[-6]),d.mean()/r.mean()])
def inputs(x,k):
    if k==3:return compact(x)
    f=features(x);c=predict(f,model)
    if k==0:return arms.index(m['roles'][c])
    return np.eye(7)[c] if k==1 else np.r_[np.eye(7)[c],f]
def design(k,x,s,mu,sd):
    a=(x-mu)/sd
    if k==4:return np.column_stack([a,s])
    return np.column_stack([a,s,a*s])
def fit(k,x,s,y):
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-7)
    if k!=3:mu[:7]=0;sd[:7]=1
    a=design(k,x,s,mu,sd);u=y.mean(0)
    if k==4:
        K=np.exp(-cdist(a,a,'sqeuclidean')/20.)
        w=np.linalg.solve(K+.5*np.eye(len(a)),y-u)
        return dict(mu=mu,sd=sd,u=u,w=w,train=a)
    center=a.mean(0);a-=center
    w=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(y-u))
    return dict(mu=mu,sd=sd,u=u,w=w,center=center)
def infer(k,x,s,b):
    a=design(k,x,s,b['mu'],b['sd'])
    a=np.exp(-cdist(a,b['train'],'sqeuclidean')/20.) if k==4 else a-b['center']
    return b['u']+a@b['w']
def route(x,k,b):
    v=inputs(x,k)
    if k==0:return v
    return int(infer(k,v[None,:],np.array([[np.log2(len(x)/400)]]),b)[0].argmin())
def main():
    prot=dict(groups=['frozen 5F','predicted type + size','type + 9 features + size','6 features + size','G2 inputs, RBF kernel ridge'],linear=10,kernel_penalty=.5,kernel_denominator=20,
        selection='inner four-fold mean per-map gain vs matched G0, including G0. Outer 10x6 folds. Final nomination by outer OOF mean gain on standard maps; holdout tests after freeze. No hyperparameter search. Charge median of 5 full decisions by truncating fixed event logs. Conditional paired map bootstrap.',
        code=digest(Path(__file__)),input=digest(hb/'features.csv'),api_calls=0,solver_calls=0)
    save(out/'protocol.json',prot)
    assert digest(dest/'model.json')==read(dest/'protocol.json')['model']
    data=list(csv.DictReader((hb/'features.csv').open(encoding='utf-8-sig')))
    N=len(data);assert N==288
    ids=np.arange(N);panel,key,fam=[np.array([r[a] for r in data]) for a in ['panel','map','family']]
    size=np.array([int(r['cities']) for r in data]);s=np.log2(size[:,None]/400)
    std=panel!='C400';strata=np.char.add(panel,fam)
    L=np.array([[float(r[a]) for a in arms] for r in data]);Y=100*(L/L.mean(1,keepdims=True)-1)
    auto=np.array([float(r['auto']) for r in data])
    coords=[];history=[];seen=set()
    archives=[np.load(d/'cases.npz') for d in (dest,g)]
    for i,r in enumerate(data):
        x=archives[int(panel[i]!='F400')][key[i]]
        assert x.tobytes() not in seen and len(x)==size[i];seen.add(x.tobytes());coords.append(x)
        folder=dest if panel[i]=='F400' else g/panel[i]
        h=[read(folder/(key[i]+'_'+str(j)+'.json'))['data'] for j in range(3)]
        for a in arms+['auto']:
            assert abs(np.mean([v[a]['length'] for v in h])-float(r[a]))<1e-8
            for v in h:assert abs(v[a]['length']-min(l for t,l in v[a]['events'] if t<=1.25))<1e-7
        assert all(v['auto']['choice']==arms[inputs(x,0)] for v in h)
        history.append(h)
    X=[np.array([inputs(x,k) for x in coords]) for k in range(4)]
    X.append(X[2])
    # Time the same code path for each policy; training maps only for fitted parameters.
    models=[{}]+[fit(k,X[k][std],s[std],Y[std]) for k in range(1,5)]
    for k in range(5):route(coords[0],k,models[k])
    rng=np.random.default_rng(571612)
    latency=np.zeros((N,5,5))
    for rep in range(5):
        for i in rng.permutation(N):
            for k in rng.permutation(5):
                start=time.perf_counter();pick=route(coords[i],k,models[k]);latency[i,k,rep]=time.perf_counter()-start
    med=np.median(latency,axis=2)
    cost=np.empty((N,5,3))
    for i in ids:
        for k in range(5):
            for j,a in enumerate(arms):
                cost[i,k,j]=np.mean([min(l for t,l in v[a]['events'] if t+med[i,k]<=1.25) for v in history[i]])
    table(out/'timing.csv',[['map','arm','median_ms','trial1','trial2','trial3','trial4','trial5']]+[[key[i],groups[k],med[i,k]*1e3,*list(latency[i,k]*1e3)] for i in ids for k in range(5)])
    print('medians',1000*np.median(med,axis=0),flush=True)
    def fold(tr,n,rng):
        f=np.full(N,-1)
        for t in sorted(set(strata[tr])):
            ix=ids[(strata==t)&tr];f[ix]=rng.permutation(len(ix))%n
        return f
    def evaluate(tr,te):
        assert not (tr&te).any() and not (tr&~std).any()
        pred=[X[0][te]]
        for k in range(1,5):
            b=fit(k,X[k][tr],s[tr],Y[tr])
            pred.append(infer(k,X[k][te],s[te],b).argmin(1))
        picks=np.array(pred).T
        return cost[ids[te,None],np.arange(5),picks],picks
    def inner(tr,seed):
        f=fold(tr,4,np.random.default_rng(seed));v=[]
        for j in range(4):
            l,_=evaluate(tr&(f!=j),f==j);v.extend(1-l/l[:,[0]])
        return int(np.mean(v,axis=0).argmax())
    predrows=[['test','repeat','map','inner_selection',*groups]]
    scores=[['test','panel','policy','maps','gain_pct','low','high','pooled_gain_pct','gain_vs_historical_auto','win_accuracy','positive_repeats','repeats','gain_without_cost']]
    def test(name,mask,splits):
        ns=len(splits)
        vals=np.full((ns,N,6),np.nan);choices=np.full((ns,N,6),-1,int)
        selected=[]
        for r,pairs in enumerate(splits):
            for j,(tr,te) in enumerate(pairs):
                assert (choices[r,te]==-1).all()
                k=inner(tr,91500+100*r+j)
                selected.append(k);l,q=evaluate(tr,te)
                vals[r,te]=np.column_stack([l,l[:,k]]);choices[r,te]=np.column_stack([q,q[:,k]])
                for i,v in zip(ids[te],q):predrows.append([name,r,key[i],groups[k],*[arms[a] for a in v]])
        assert np.isfinite(vals[:,mask]).all() and (choices[:,mask]>=0).all()
        for t in ['all']+sorted(set(panel[mask])):
            use=mask if t=='all' else mask&(panel==t)
            arr=vals[:,use];q=choices[:,use]
            delta=100*(1-arr/arr[:,:,[0]])
            raw=L[ids[use][None,:,None],q]
            rs=np.random.default_rng(561518)
            a=strata[use];draw=np.hstack([rs.choice(v,(10000,len(v))) for b in sorted(set(a)) for v in [np.where(a==b)[0]]])
            ci=np.percentile(delta.mean(0)[draw].mean(1),[2.5,97.5],axis=0)
            for k,label in enumerate(groups+['nested']):
                v=[name,t,label,int(use.sum()),delta[:,:,k].mean(),*ci[:,k],100*(1-arr[:,:,k].mean()/arr[:,:,0].mean()),100*(1-(arr[:,:,k]/auto[use]).mean()),(q[:,:,k]==L[use].argmin(1)).mean(),int((delta[:,:,k].mean(1)>0).sum()),ns,100*(1-(raw[:,:,k]/raw[:,:,0]).mean())]
                scores.append(v)
                if t=='all':print(name,label,np.round(v[4:10],4),v[10])
        return (1-vals[:,mask,:5]/vals[:,mask,0,None]).mean((0,1)),np.bincount(selected,minlength=5)
    rng=np.random.default_rng(561517);splits=[]
    for r in range(10):
        f=fold(std,6,rng);splits.append([(std&(f!=j),f==j) for j in range(6)])
    gains,counts=test('cv',std,splits);best=int(gains.argmax())
    print('pick',best,counts,flush=True)
    freeze=dict(policy=groups[best],inner_counts=counts.tolist(),rows=int(std.sum()),protocol=digest(out/'protocol.json'),model={k:v.tolist() for k,v in models[best].items()},base_model=digest(dest/'model.json'))
    save(out/'nomination.json',freeze)
    test('size_out',std,[[(std&(size!=n),std&(size==n)) for n in (200,400,600)]])
    test('family_out',std,[[(std&(fam!=t),std&(fam==t)) for t in m['labels']]])
    test('novel',~std,[[(std,~std)]])
    table(out/'metrics.csv',scores);table(out/'predictions.csv',predrows)
    save(out/'audit.json',dict(records=3456,maps=N,median_ms=(1000*np.median(med,axis=0)).tolist(),affected=(cost>L[:,None,:]+1e-8).sum((0,2)).tolist(),finished=True))
if __name__=='__main__':main()
