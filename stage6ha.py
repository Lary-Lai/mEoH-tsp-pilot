import sys,time,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6g import out as src,roles,c,g,np,read,save,table,gain,fixed,digest
from scipy.spatial.distance import cdist,pdist
from scipy.cluster.hierarchy import linkage
from scipy.stats import spearmanr
out=c.base/'20261216_阶段6HA细粒度特征预测'
out.mkdir(exist_ok=True)
plan=dict(source=digest(src/'protocol.json'),script=digest(Path(__file__)),roles=roles,api=0,folds='10 map blocks each 3 sizes x 7 distributions. Seeds never split. 6G labels reused, exploratory only.',primary='fine vs fixed R0 and same kernel with legacy inputs. Also frozen addQ, size x predicted class lookup. Fixed RBF ridge lambda 1, standardized mean square distance, no tuning. Predict mean percent gain vs R0. Replay at 1.25s minus median of 3 inference costs. Screen: mean >=0.10%, positive 95% lower and three positive seed means vs fixed and addQ. Extra features must also beat legacy with positive lower bound. Bootstrap conditional on OOF choices.')
fixed(out/'plan.json',plan)
meta=read(src/'protocol.json');assert roles==meta['roles']
keys=sorted(meta['hashes']);N=len(keys);assert N==210 and len(set(meta['hashes'].values()))==N
blocks=np.array([sorted(set(k[:3] for k in keys)).index(k[:3]) for k in keys])
cells=np.array([k[4:] for k in keys]);assert all(list(cells[blocks==j])==list(cells[:21]) for j in range(10)) and len(set(cells))==21
def rows(t,s):
    with (src/(t+'_'+s+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sol=sum([rows(t,'solves') for t in 'AB'],[])
L={(v['map'],int(v['seed']),v['role']):float(v['length']) for v in sol}
assert len(L)==len(sol)==2520
seeds={k:sorted(set(s for m,s,a in L if m==k)) for k in keys}
z=np.array([[[L[k,s,a] for a in roles] for s in seeds[k]] for k in keys]);assert z.shape==(210,3,4)
Y=gain(z.mean(1),z.mean(1)[:,0,None])
ref={v['map']:[float(v['seed'+str(j)]) for j in range(3)] for t in 'AB' for v in rows(t,'replay') if v['policy']=='addQ'}
with np.load(src/'cases.npz') as ar:maps=[ar[k] for k in keys]
assert all(g.p.base.fingerprint(x)==meta['hashes'][k] for x,k in zip(maps,keys))
def features(x,fine):
    y=np.r_[np.log2(len(x)/400),c.inputs(x,4)]
    if not fine:return y
    d=cdist(x,x);p=np.partition(d,[1,2,5,15],axis=1)
    a,b,e,h=p[:,[1,2,5,15]].T
    tree=linkage(pdist(x),method='single')[:,2]
    extra=[]
    for v in [a,e,h,tree]:
        med=np.median(v)+1e-12
        extra.extend([v.std()/v.mean(),*list(np.quantile(v,[.1,.9,.99])/med),np.mean(v>2*med)])
    return np.r_[y,extra,np.mean(a/b),np.std(a/b),np.mean(e/h),np.std(e/h),sum(tree[-5:])/tree.sum(),tree[-1]/tree.mean(),np.ptp(x[:,0])/np.ptp(x[:,1])]
X=np.array([features(x,True) for x in maps]);assert np.isfinite(X).all()
np.savez(out/'features.npz',X=X,Y=Y,keys=keys,fold=blocks)
def fit(x,y):
    mu=x.mean(0);sd=x.std(0).clip(1e-7);u=y.mean(0);a=(x-mu)/sd
    w=np.linalg.solve(np.exp(-cdist(a,a,'sqeuclidean')/(2*x.shape[1]))+np.eye(len(x)),y-u)
    return mu,sd,u,a,w
def predict(x,m):
    mu,sd,u,a,w=m
    return u+np.exp(-cdist(((x-mu)/sd)[None],a,'sqeuclidean')/(2*len(x)))[0]@w
methods=['lookup','legacy','fine']
pred={m:np.zeros_like(Y) for m in methods};cost={m:np.zeros(N) for m in methods}
typ=X[:,1:8].argmax(1)
for j in range(10):
    tr=blocks!=j
    models={m:fit(x[tr],Y[tr]) for m,x in [('legacy',X[:,:17]),('fine',X)]}
    lut={}
    for n in np.unique(X[:,0]):
        for a in range(7):
            mask=tr&(X[:,0]==n);sub=mask&(typ==a)
            lut[n,a]=Y[sub if sub.any() else mask].mean(0)
    for i in np.where(~tr)[0]:
        for m in methods:
            ts=[]
            for _ in range(3):
                t=time.perf_counter();x=features(maps[i],m=='fine')
                y=lut[x[0],x[1:8].argmax()] if m=='lookup' else predict(x,models[m])
                a=int(y.argmax());ts.append(time.perf_counter()-t)
            pred[m][i]=y;cost[m][i]=np.median(ts)
    print('fold',j+1,flush=True)
vals={'fixed':z[:,:,0],'addQ':np.array([ref[k] for k in keys])}
records=[['map','fold','method','role','ms','pred0','pred1','pred2','pred3','seed0','seed1','seed2']]
details={}
for m in methods:
    sel=pred[m].argmax(1);ls=[]
    for i,k in enumerate(keys):
        a=sel[i];l=[]
        for j in range(3):
            v=read(src/k[0]/f'{k}_{j}_{a}.json')
            assert v['seed']==seeds[k][j] and v['role']==roles[a] and v['key']==k and v['length']==z[i,j,a]
            l.append(min(q for t,q in v['events'] if t+cost[m][i]<=1.25))
        ls.append(l);records.append([k,blocks[i],m,roles[a],cost[m][i]*1000,*pred[m][i],*l])
    vals[m]=np.array(ls);raw=Y[np.arange(N),sel]
    details[m]=dict(raw=raw.mean(),ms=np.median(cost[m])*1000,choices=np.bincount(sel,minlength=4).tolist(),wins=int(sum(raw>0)),loss=int(sum(raw<0)),rho=[float(spearmanr(pred[m][:,i],Y[:,i])[0]) for i in range(1,4)])
table(out/'predictions.csv',records)
ix=np.random.default_rng(61618).integers(10,size=(10000,10,21))
res={};lines=['# 6H-A 地图特征预测能力','', '使用6G历史地图分10折，每折保留全部21种规模与分布组合。同图三个种子同进同出。只用训练折学习相对固定算法的路线缩短比例。按每图三次预测耗时的中位数扣减1.25秒预算后回放。正值表示路线更短。区间按规模和分布分层重采样一万次，未计入重新训练的不确定性。','', 'fixed 为固定强算法，addQ 为冻结的三角色路由，lookup 为按规模和预测类型查表，legacy 和 fine 使用相同核岭回归，后者增加局部结构特征。','','|策略|参照|平均改善 %|95% 区间|正收益折数|','|---|---|---:|---|---:|']
for m in methods:
    for r in ['fixed','addQ']+(['legacy','lookup'] if m=='fine' else []):
        d=gain(vals[m].mean(1),vals[r].mean(1));s=gain(vals[m],vals[r]).mean(0)
        lo,hi=np.percentile(d.reshape(10,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
        folds=d.reshape(10,21).mean(1)
        res[m+'_'+r]=dict(avg=d.mean(),low=lo,high=hi,seeds=s.tolist(),folds=folds.tolist(),scale=d.reshape(10,3,7).mean((0,2)).tolist(),passed=bool(lo>0 and d.mean()>=.1 and min(s)>0))
        lines.append(f'|{m}|{r}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|{sum(folds>0)}/10|')
ok=all(res['fine_'+r]['passed'] for r in ['fixed','addQ']) and res['fine_legacy']['low']>0
lines+=['','细粒度方案'+('通过' if ok else '未通过')+'离线筛选。历史数据仅用于探索，不能代替独立新图确认。']
save(out/'summary.json',dict(results=res,details=details,passed=ok))
(out/'6H-A实验报告.md').write_text('\n'.join(lines),encoding='utf8')
print(details,ok)
