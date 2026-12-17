from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage5f_router import base,dest,read,save,digest,features,predict,table,np,csv,time
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import squareform
g=base/'20261215_阶段5G路由泛化'
ha=base/'20261215_阶段5H-A选择收益上限'
out=base/'20261215_阶段5H-B规模与特征验证'
out.mkdir(exist_ok=True)
protocol=dict(primary='252 standard maps. Compare frozen 5F predicted category plus log2(n/400) and interactions vs category only. Mean paired per-map percentage length reduction; pooled length secondary. Fixed ridge penalty 10, train-fold standardization of geometry only. No tuning.',
 tests='10 repeats of stratified 6-fold by map. Hold out each size or family on standard maps. Train on all standard maps and score 36 novel maps once. Exclude historical solver time changes; no new solver calls. Descriptive 95% intervals conditional on cross-fit losses.',api_calls=0,solver_calls=0,seed=561517)
save(out/'protocol.json',protocol)
audit=read(ha/'audit.json');m=read(dest/'model.json');model=np.array(m['centers']),np.array(m['scale'])
assert digest(dest/'model.json')==read(dest/'protocol.json')['model']
names=['radius','split','bridge']
def geom(x):
    n=len(x);f=features(x)
    scale=np.linalg.norm(x-x.mean(0),axis=1).mean()
    r,ix=cKDTree(x).query(x,k=41)
    a=r[:,[1,10,40]]
    new=[*(a.mean(0)*np.sqrt(n)/scale),*(a.std(0)/a.mean(0)),np.quantile(a[:,1],.9)/np.quantile(a[:,1],.1)]
    for k in [8,24]:
        y=x[ix[:,1:k+1]];y-=y.mean(1,keepdims=True)
        eig=np.linalg.eigvalsh(y.transpose(0,2,1)@y)
        u=eig[:,0]/np.maximum(eig[:,1],1e-12)
        new.extend([u.mean(),u.std()])
    d=squareform(pdist(x));d[d==0]=1e-12;np.fill_diagonal(d,0)
    tree=minimum_spanning_tree(d).tocoo()
    deg=np.bincount(np.r_[tree.row,tree.col],minlength=n)
    new.extend([np.mean(deg==1),np.mean(deg>=3),np.quantile(tree.data,.95)/np.median(tree.data),np.mean(tree.data>3*np.median(tree.data))])
    return np.r_[f,new]
header='aspect radial_cv hole kurtosis mst_cv gap1 gap2 gap3 mst_scale r1 r10 r40 cv1 cv10 cv40 spread10 direction8 dir_sd8 direction24 dir_sd24 leaves branches mst_tail long_edges'.split()
rows=[];seen=set();timing=[]
for tag,folder in [('F400',dest),('B200',g/'B200'),('B600',g/'B600'),('C400',g/'C400')]:
    file=folder/'per_seed.csv'
    assert digest(file)==audit['panels'][tag]['csv']
    data=list(csv.DictReader(file.open(encoding='utf-8-sig')))
    lut={(r['map'],int(r['group']),r['arm']):r for r in data}
    assert len(lut)==len(data)==audit['panels'][tag]['rows']
    with np.load((dest if folder==dest else g)/'cases.npz') as archive:
        for key in sorted(set(r['map'] for r in data)):
            x=archive[key];h=x.tobytes()
            assert h not in seen;seen.add(h)
            t=time.perf_counter();f=geom(x);pred=predict(f[:9],model);timing.append((time.perf_counter()-t)*1000)
            y=[]
            for s in range(3):
                group=[lut[key,s,n] for n in names+['auto']]
                assert len(set(r['seed'] for r in group))==1 and group[3]['prediction']==m['labels'][pred]
                y.append([float(r['length']) for r in group])
            rows.append([tag,key,group[0]['type'],len(x),pred,*np.mean(y,0),*f])
assert len(rows)==288
table(out/'features.csv',[['panel','map','family','cities','predicted_class_id',*names,'auto',*header]]+rows)
tag,key,family=[np.array([r[k] for r in rows]) for k in range(3)]
A=np.array([r[3:] for r in rows]);N=A[:,0];P=np.eye(7)[A[:,1].astype(int)]
L=A[:,2:5];auto=A[:,5];F=A[:,6:]
assert F.shape==(288,len(header)) and np.isfinite(F).all()
S=np.log2(N[:,None]/400)
Y=100*(L/L.mean(1,keepdims=True)-1)
std=tag!='C400';idx=np.arange(len(L))
strata=np.char.add(tag,family)
rng=np.random.default_rng(protocol['seed'])
methods=['size','type','type_size','old9','old9_size','all_geo','all_geo_size','combined','true_type_size']
def fit(tr,ts):
    def normalize(x):
        return (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-7)
    z=normalize(F)
    def withsize(x):return np.c_[x,S,x*S]
    true=np.column_stack([family==t for t in m['labels']]).astype(float)
    designs=[S,P,withsize(P),z[:,:9],withsize(z[:,:9]),z,withsize(z),withsize(np.c_[P,z]),withsize(true)]
    picks=[];err=[]
    for X in designs:
        X=X-X[tr].mean(0);a=X[tr];u=Y[tr].mean(0)
        coef=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(Y[tr]-u))
        pred=X[ts]@coef+u
        picks.append(pred.argmin(1));err.append(abs(pred-Y[ts]).mean(1))
    return np.array(picks).T,np.array(err).T
methods2=methods+['auto']
outputs=[['test','panel','method','map_count','gain_auto_pct','gain_fixed_pct','winner_accuracy','mae_pp','pooled_vs_auto_pct','best_fixed']]
comparisons=[['test','panel','left','right','mean_map_gain_pct','low','high','pooled_gain_pct','positive_repeats','repeats']]
preds=[['test','repeat','map',*methods]]
def evaluate(test,valid,splits):
    choice=np.full((len(splits),288,len(methods)),-1,int);errors=np.zeros_like(choice,float)
    for rep,pairs in enumerate(splits):
        for tr,ts in pairs:
            assert not (tr&ts).any() and not (tr&~std).any() and (choice[rep,ts]==-1).all()
            choice[rep,ts],errors[rep,ts]=fit(tr,ts)
        assert (choice[rep,valid]>=0).all()
        for i in idx[valid]:preds.append([test,rep,key[i],*[names[k] for k in choice[rep,i]]])
    lengths=L[idx[None,:,None],choice]
    for panel in ['all']+sorted(set(tag[valid])):
        mask=valid if panel=='all' else valid&(tag==panel)
        ind=idx[mask];fixed=L[mask].mean(0).argmin()
        score=lengths.mean(0)[mask];base=L[mask,fixed]
        for j,n in enumerate(methods):
            outputs.append([test,panel,n,len(ind),100*(1-np.mean(score[:,j]/auto[mask])),100*(1-np.mean(score[:,j]/base)),np.mean(choice[:,mask,j]==L[mask].argmin(1)),errors[:,mask,j].mean(),100*(1-score[:,j].mean()/auto[mask].mean()),names[fixed]])
        rs=np.random.default_rng(516517)
        draws=np.hstack([rs.choice(v,(10000,len(v))) for k in sorted(set(strata[mask])) for v in [idx[mask&(strata==k)]]])
        def get(n):return lengths[:,:,methods.index(n)] if n in methods else auto[None,:]
        for left,right in [('type_size','type'),('old9_size','old9'),('all_geo_size','all_geo'),('all_geo_size','old9_size'),('combined','type_size'),('type_size','auto'),('combined','auto'),('all_geo_size','auto'),('old9_size','auto'),('true_type_size','type_size')]:
            a,b=get(left),get(right)
            delta=100*(1-a/b)
            ci=np.percentile(delta.mean(0)[draws].mean(1),[2.5,97.5])
            v=[test,panel,left,right,delta[:,mask].mean(),*ci,100*(1-a[:,mask].mean()/b[:,mask].mean()),int((delta[:,mask].mean(1)>0).sum()),len(a)]
            comparisons.append(v)
            if panel=='all' or (left,right)==('type_size','type'):print(*v[:4],np.round(v[4:8],4),v[8])
splits=[]
for _ in range(10):
    fold=np.full(288,-1)
    for st in sorted(set(strata[std])):
        ids=idx[strata==st];assert len(ids)==12
        fold[ids]=rng.permutation(12)%6
    splits.append([(std&(fold!=j),fold==j) for j in range(6)])
evaluate('cv',std,splits)
evaluate('size_out',std,[[(std&(N!=n),std&(N==n)) for n in (200,400,600)]])
evaluate('family_out',std,[[(std&(family!=t),std&(family==t)) for t in m['labels']]])
evaluate('novel',~std,[[(std,~std)]])
table(out/'metrics.csv',outputs);table(out/'contrasts.csv',comparisons);table(out/'predictions.csv',preds)
save(out/'audit.json',dict(maps=len(seen),rows=3456,feature_ms_median=np.median(timing),code=digest(Path(__file__)),api_calls=0,solver_calls=0))
