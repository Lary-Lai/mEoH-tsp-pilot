"""6B: shared offline candidate evaluation, dynamic portfolios, independent timed test."""
from pathlib import Path
import sys,os,random,time,warnings,inspect
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage5hc as c
import stage5g as g
from stage5f_router import np,read,save,digest,table
from scipy.spatial.distance import cdist
out=c.base/'20261216_阶段6B角色池与等预算选择'
hd=c.base/'20261215_阶段5H-D冻结独立复验'
A=c.arms+['nearest','density_soft','density_wide','sparse_first','double_end','regret','axis_bands','polar','split3','split8','radius_relocate','near_deep']
B=1.25
def join(parts,d):
    r=parts.pop(0)
    while parts:
        b=parts.pop(min(range(len(parts)),key=lambda j:d[np.ix_(r,parts[j])].min()))
        best=np.inf
        for a in (b,b[::-1]):
            u,v=np.roll(r,-1),np.roll(a,-1)
            cost=d[np.ix_(r,v)]+d[np.ix_(u,a)]-d[r,u,None]-d[a,v][None,:]
            i,j=np.unravel_index(cost.argmin(),cost.shape)
            if cost[i,j]<best:
                best=cost[i,j];joined=np.r_[np.roll(r,-i-1),np.roll(a,-j-1)]
        r=joined
    return r
def construct(n,x,d,seed):
    rng=np.random.default_rng(seed);N=len(x);ids=np.arange(N);start=rng.integers(N)
    if n in ('nearest','near_deep'):return g.greedy(d,ids,start)
    if n.startswith('density') or n=='sparse_first':
        k,p={'density_soft':(5,.18),'density_wide':(30,.50),'sparse_first':(10,-.25)}[n]
        scale=np.partition(d,k,axis=1)[:,k]
        return g.greedy(d/np.maximum(scale,1e-10)[None,:]**p,ids,start)
    if n=='radius_relocate':return g.build(1,x,d,seed)
    if n=='axis_bands':return g.build(3,x,d,seed)
    if n=='polar':
        a=x-x.mean(0);angle=(np.arctan2(a[:,1],a[:,0])+rng.uniform(0,2*np.pi))%(2*np.pi)
        group=(angle*np.sqrt(N)/(2*np.pi)).astype(int)
        return np.lexsort((np.linalg.norm(a,axis=1)*np.where(group%2,1,-1),group))
    if n.startswith('split'):
        _,lab=g.kmeans2(x,int(n[-1]),iter=10,minit='++',seed=int(seed))
        return join([g.greedy(d,b,rng.choice(b)) for b in [ids[lab==j] for j in np.unique(lab)]],d)
    if n=='double_end':
        r=[start];free=np.ones(N,bool);free[start]=False
        for _ in range(N-1):
            a,b=np.where(free,d[[r[0],r[-1]]],np.inf)
            i,j=a.argmin(),b.argmin()
            if a[i]<b[j]:r.insert(0,i);free[i]=False
            else:r.append(j);free[j]=False
        return np.array(r)
    assert n=='regret'
    # Penalize a next city whose nearest remaining continuation is long.
    r=[start];free=np.ones(N,bool);free[start]=False
    while len(r)<N:
        avail=ids[free];dist=d[r[-1],avail]
        if len(avail)==1:r.append(avail[0]);break
        k=min(4,len(avail));ix=np.argpartition(dist,k-1)[:k]
        cont=np.partition(d[np.ix_(avail[ix],avail)],1,axis=1)[:,1]
        pick=avail[ix[(dist[ix]+.5*cont).argmin()]]
        r.append(pick);free[pick]=False
    return np.array(r)
def improve(n,r,d,near):
    r=g.polish(r,d,near)
    if n=='near_deep':return g.polish(r,d,near)
    if n!='radius_relocate':return r
    for _ in range(6):
        u=np.roll(r,1);v=np.roll(r,-1);nxt=np.empty(len(r),int);nxt[r]=v
        a=near[r];b=nxt[a]
        delta=(d[u,v]-d[u,r]-d[r,v])[:,None]+d[a,r[:,None]]+d[r[:,None],b]-d[a,b]
        delta[(a==r[:,None])|(b==r[:,None])]=np.inf
        i,j=np.unravel_index(delta.argmin(),delta.shape)
        if delta[i,j]>=-1e-12:break
        city=r[i];r=np.delete(r,i);r=np.insert(r,np.where(r==a[i,j])[0][0]+1,city)
    return r
def solve(n,x,s,budget):
    if n in c.arms:
        try:
            g.cap=budget;return g.run(n,x,s,0)
        finally:g.cap=B
    t=time.perf_counter();d=cdist(x,x);near=d.argsort(1)[:,1:17];ev=[];i=0
    while time.perf_counter()-t<budget:
        r=improve(n,construct(n,x,d,s+i),d,near)
        l=d[r,np.roll(r,-1)].sum();stamp=time.perf_counter()-t
        if stamp<=budget and (not ev or l<ev[-1][1]):ev.append([stamp,l]);route=r.tolist()
        i+=1
    return dict(length=ev[-1][1],route=route,events=ev,elapsed=time.perf_counter()-t)
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
def maps_for(part,count):
    return {f'{part}{i:02}_{n}_{t}':g.generate(n,t,501000000+(part=='test')*1000000+i*1000+j*100+k)
        for i in range(count) for j,n in enumerate((200,400,600)) for k,t in enumerate(g.labels)}
def gain(a,b):return 100*(1-a/b)
def fit(X,S,L):
    return c.fit(4,X,S,100*(L/L.mean(1,keepdims=True)-1))
def pick(pred,pool):
    pool=np.array(sorted(pool))
    return pool[pred[:,pool].argmin(1)]
def portfolios(maps,L):
    X=np.array([c.inputs(x,4) for x in maps.values()]);S=np.log2(np.array([len(x) for x in maps.values()])[:,None]/400)
    pred=np.empty_like(L);idx=np.arange(len(L))
    for r in range(6):
        te=idx//21==r
        pred[te]=c.infer(4,X[te],S[te],fit(X[~te],S[~te],L[~te]))
    Q=gain(L,L[:,[0]]).mean(0)
    rows=[['group','slot','pool','candidate','Q','C','pareto','selected']]
    pools={}
    for group in ['quality','complement','pareto']:
        pool=[1]
        for slot in [1,2]:
            cur=L[idx,pick(pred,pool)]
            ids=[j for j in range(len(A)) if j not in pool]
            vals=np.array([[Q[j],gain(L[idx,pick(pred,pool+[j])],cur).mean()] for j in ids])
            front=np.array([not np.any(np.all(vals>=v,1)&np.any(vals>v,1)) for v in vals])
            norm=(vals-vals.min(0))/np.maximum(np.ptp(vals,axis=0),1e-12)
            score={'quality':vals[:,0],'complement':vals[:,1],'pareto':np.where(front,-np.linalg.norm(1-norm,axis=1),-np.inf)}[group]
            win=ids[score.argmax()]
            for j,v,f in zip(ids,vals,front):rows.append([group,slot,'+'.join(A[h] for h in pool),A[j],*v,bool(f),win==j])
            pool.append(win)
        pools[group]=sorted(pool)
    return pools,rows,fit(X[:84],S[:84],L[:84]),fit(X,S,L)
def trial(x,s,spec):
    pool,b=spec
    t=time.perf_counter()
    if b is None:n=pool[0];dt=0.
    else:
        v=c.infer(4,c.inputs(x,4)[None,:],np.array([[np.log2(len(x)/400)]]),b)
        n=int(pick(v,pool)[0]);dt=time.perf_counter()-t
    v=solve(A[n],x,s,B-dt)
    return dict(**v,selected=A[n],selection=dt)
def record(part,maps,seeds,specs):
    directory=out/part;directory.mkdir(exist_ok=True)
    result=np.empty((len(maps),seeds,len(specs)));keys=list(specs)
    rows=[['map','seed','arm','selected','length','selection','elapsed','warnings']]
    for i,(key,x) in enumerate(maps.items()):
        for j in range(seeds):
            check();s=601000000+(part=='test')*20000000+(i*seeds+j)*20000
            order=keys.copy();random.Random(91600+s).shuffle(order)
            for name in order:
                check();f=directory/f'{key}_{j}_{name}.json'
                if f.exists():v=read(f)
                else:
                    with warnings.catch_warnings(record=True) as log:
                        warnings.simplefilter('once');v=trial(x,s,specs[name])
                        v.update(seed=s,arm=name,map=key,warnings=[str(w.message) for w in log])
                assert v['seed']==s and v['arm']==name and v['map']==key and A.index(v['selected']) in specs[name][0]
                assert sorted(v['route'])==list(range(len(x)))
                y=x[v['route']]
                assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
                assert abs(v['length']-min(l for t,l in v['events']))<1e-7 and max(t for t,l in v['events'])+v['selection']<=B+1e-10
                if not f.exists():check();save(f,v)
                result[i,j,keys.index(name)]=v['length']
                rows.append([key,s,name,v['selected'],v['length'],v['selection'],v['elapsed'],len(v['warnings'])])
            done=i*seeds+j+1
            save(out/'state.json',dict(status='running',phase=part,groups=done,total_groups=len(maps)*seeds,runs=done*len(keys),total_runs=result.size,pid=os.getpid(),updated=time.strftime('%F %T')))
            print(time.strftime('%T'),part,done,key,flush=True)
    table(out/(part+'.csv'),rows)
    return result.mean(1)
def prepare():
    out.mkdir(exist_ok=True)
    dev=maps_for('dev',6);test=maps_for('test',8);allmaps={**dev,**test}
    hashes={k:g.p.base.fingerprint(x) for k,x in allmaps.items()}
    assert len(set(hashes.values()))==294
    paths=[Path(__file__),c.here/'stage5hc.py' if hasattr(c,'here') else g.here/'stage5hc.py',g.here/'stage5g.py',Path(inspect.getfile(g.coords)),*g.files.values(),hd/'G4.json']
    plan=dict(files={str(v):digest(v) for v in paths},hashes=hashes,arms=A,api_calls=0,cap=B,
      design='126 dev maps x2 seeds x15, 168 holdout x3 seeds. Shared development runs. Begin with split, add two using standalone Q vs radius, marginal C via cross-fitted G4-style masked routing, or Pareto closest to ideal after min-max normalization. All arms scored equally. Freeze 84-map model vs update using 126 maps. Identical policies share traces. Primary updated Pareto beats updated Q and C with both paired stratified lower 95% bounds positive. Benchmark old G4 secondary. Per map average seeds then percent shortening. No generation or API.')
    if (out/'protocol.json').exists():
        assert read(out/'protocol.json')==plan
        with np.load(out/'cases.npz') as f:assert all(np.array_equal(f[k],x) for k,x in allmaps.items())
    else:
        for folder in [hd,c.dest,c.g,g.dev,g.old.OUT.with_name('20261215_TSP400_阶段5D独立分工'),g.old.OUT,g.old.previous.OUT,g.old.prior.OUT]:
            with np.load(folder/'cases.npz') as f:assert not set(hashes.values()).intersection(g.p.base.fingerprint(f[k]) for k in f.files)
        np.savez(out/'cases.npz',**allmaps);save(out/'protocol.json',plan)
    return dev,test
def changes(maps,L,pools,model):
    X=np.array([c.inputs(x,4) for x in maps.values()]);S=np.log2(np.array([len(x) for x in maps.values()])[:,None]/400)
    p=c.infer(4,X[84:],S[84:],model);z=L[84:];idx=np.arange(len(z))
    rows=[['group','removed','replacement','development_gain_pct']]
    for n,pool in pools.items():
        original=z[idx,pick(p,pool)]
        for j in pool:
            left=[k for k in pool if k!=j]
            for k in [None]+[a for a in range(len(A)) if a not in pool]:
                alt=left if k is None else left+[k]
                rows.append([n,A[j],A[k] if k is not None else 'none',gain(z[idx,pick(p,alt)],original).mean()])
    return rows
def specs_for(pools,frozen,updated):
    specs={'oldG4':([0,1,2],{k:np.array(v) for k,v in read(hd/'G4.json').items()})}
    aliases={}
    for mode,b in [('frozen',frozen),('updated',updated)]:
        for name,pool in pools.items():
            alias=mode+'_'+name
            key=mode+'_'+'_'.join(map(str,pool))
            specs[key]=(pool,b);aliases[alias]=key
    return specs,aliases
def analyze(L,specs,aliases):
    get=lambda key:L[:,list(specs).index(aliases.get(key,key))]
    comparisons=[('updated_pareto','updated_quality'),('updated_pareto','updated_complement')]
    for n in ('quality','complement','pareto'):
        comparisons.extend([('updated_'+n,'frozen_'+n),('updated_'+n,'oldG4')])
    draw=np.random.default_rng(61716).integers(8,size=(10000,8,21))
    rows=[['left','right','gain_pct','low','high','wins','ties','losses']]
    for l,r in comparisons:
        d=gain(get(l),get(r))
        ci=np.percentile(d.reshape(8,21)[draw,np.arange(21)].mean((1,2)),[2.5,97.5])
        rows.append([l,r,float(d.mean()),*ci,int((d>1e-9).sum()),int((abs(d)<=1e-9).sum()),int((d< -1e-9).sum())])
    return rows,all(row[3]>0 for row in rows[1:3])
def main():
    dev,test=prepare();check()
    for i in range(len(A)):trial(g.generate(400,'uniform',471234567),470000000,([i],None))
    L=record('dev',dev,2,{n:([i],None) for i,n in enumerate(A)})
    pools,scores,frozen,updated=portfolios(dev,L)
    table(out/'scores.csv',scores);table(out/'development_changes.csv',changes(dev,L,pools,frozen))
    specs,aliases=specs_for(pools,frozen,updated)
    freeze=dict(nominations={k:[A[i] for i in v] for k,v in pools.items()},aliases=aliases,dev=digest(out/'dev.csv'),protocol=digest(out/'protocol.json'))
    for name,b in [('frozen',frozen),('updated',updated)]:
        f=out/(name+'.json');data={k:v.tolist() for k,v in b.items()}
        if f.exists():assert read(f)==data
        else:save(f,data)
        freeze[name]=digest(f)
    if (out/'freeze.json').exists():assert read(out/'freeze.json')==freeze
    else:save(out/'freeze.json',freeze)
    lines=['# 阶段 6B 角色池选择与独立检验','','从 split 出发，每组新增两个角色。使用相同的 15 个候选和相同开发记录。','']
    for k,v in freeze['nominations'].items():lines.append(k+' 组合为 '+'、'.join(v)+'。')
    lines+=['','冻结模型使用前 84 张开发图，更新模型使用全部 126 张。移除与替换只在开发图诊断，不用于更改提名。相同角色集合与模型复用同一份求解结果。']
    (out/'6B-AB.md').write_text('\n'.join(lines),encoding='utf8')
    V=record('test',test,3,specs)
    rows,passed=analyze(V,specs,aliases)
    table(out/'comparisons.csv',rows)
    lines+=['','## 独立复验','','主检验'+('通过' if passed else '未通过')+'。168 张独立地图，每图三个种子。各组均限时 1.25 秒，含选择时间。先对同图种子平均，再按图计算相对改善。分层配对重采样一万次。仅前两项是主检验。','','|方案|对照|平均缩短 %|95% 区间 %|','|---|---|---:|---:|']
    for l,r,d,lo,hi,*_ in rows[1:]:lines.append(f'|{l}|{r}|{d:.4f}|[{lo:.4f}, {hi:.4f}]|')
    lines+=['','结果只检验固定候选池的选择，尚未检验 LLM 在线进化收益。']
    (out/'阶段6B实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    save(out/'state.json',dict(status='completed',passed=passed,dev_runs=3780,test_runs=V.size*3))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(out/'state.json',dict(status='paused' if isinstance(e,InterruptedError) else 'error',reason=str(e),dev_runs=len(list((out/'dev').glob('*.json'))),test_runs=len(list((out/'test').glob('*.json')))))
        raise
