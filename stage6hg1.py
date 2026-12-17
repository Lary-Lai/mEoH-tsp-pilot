import sys,time,math,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6hc_pre import *
from stage6g import g
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage
from bisect import bisect_right
root=src.parent
g0=root/'20261216_阶段6HG0误淘汰诊断'
dest=root/'20261216_阶段6HG1候选潜力预测';dest.mkdir(exist_ok=True)
cfg=read(g0/'design.json')['config']
fixed(dest/'plan.json',dict(config=cfg,roles=roles,script=digest(Path(__file__)),api=0,design='10 map-block folds. Compare G0 minimum, G1 recent gain x0.25, G2 stagnation penalty 0.2 percentage points per full window, G3 log-time extrapolation capped at 2%, G4 pooled ridge remaining gain, G5 adds geometry interactions. Per-candidate features only, ridge lambda 100 standardized train only. D predicts at both stages, observes only surviving pair after 50 ms. Median of 3 timed scoring calls including geometry once per race. Primary net route gain vs matched G0. Diagnostic only.'))
def geo(x):
    d=pdist(x);tree=linkage(d,method='single')[:,2]
    e=np.linalg.eigvalsh(np.cov(x.T))
    return np.array([tree.std()/tree.mean(),tree[-1]/tree.mean(),tree[-5:].sum()/tree.sum(),e[0]/e[1],d.std()/d.mean(),tree.mean()*len(x)**.5/d.mean()])
def value(ev,t):
    i=bisect_right(ev,(t,math.inf))-1
    assert i>=0
    return ev[i][1]
def feat(ev,a,n,t,b):
    l=ev[-1][1];at=lambda u:value(ev,max(u,ev[0][0]))
    v=np.log([ev[0][1]/l,at(t*.5)/l,at(t*.75)/l])*100
    w=[*v,(t-ev[-1][0])/t,ev[0][0]/t,len(ev),n/400,t/100,b/1000,math.log(l/ev[0][1]+1)]
    return np.array(w+[float(j==a) for j in range(4)]+[u*float(j==a) for j in range(4) for u in w[:8]])
def expand(X,P):
    return np.column_stack([X,P,(X[:,9:13,None]*P[:,None,:]).reshape(len(X),-1)])
def fit(x,y):
    mu=x.mean(0);sd=x.std(0).clip(1e-6);A=(x-mu)/sd
    w=np.linalg.solve(A.T@A+100*np.eye(x.shape[1]),A.T@(y-y.mean()))/sd
    return w,y.mean()-mu@w
def choose(m,obs,n,t,b,model,p):
    def score(a):
        e=obs[a];l=e[-1][1];q=math.log(l)*100
        if m==0:return q
        if m==2:return q+.2*(t-e[-1][0])/t
        if m==1:return q-.25*100*math.log(value(e,max(t/2,e[0][0]))/l)
        lo=max(t/3,e[0][0])
        if lo>=t:return q
        return q-min(2,100*math.log(value(e,lo)/l)*math.log(b/t)/math.log(t/lo))
    if m<4:return sorted(obs,key=lambda a:(score(a),a))
    ids=list(obs);X=np.array([feat(obs[a],a,n,t,b) for a in ids])
    if m==5:X=expand(X,np.tile(p,(len(X),1)))
    w,u=model;v=np.log([obs[a][-1][1] for a in ids])*100-X@w-u
    return [ids[i] for i in np.argsort(v,kind='stable')]
def prefix(ev,t):return ev[:bisect_right(ev,(t,math.inf))]
with np.load(src/'cases.npz') as ar:maps=[ar[k] for k in keys]
assert len(set(g.p.base.fingerprint(x) for x in maps))==210
features=[geo(x) for x in maps];events=[]
for i,k in enumerate(keys):
    assert g.p.base.fingerprint(maps[i])==read(src/'protocol.json')['hashes'][k]
    for j in range(3):
        ls=[]
        for a in range(4):
            v=read(src/k[0]/f'{k}_{j}_{a}.json')
            if a==0:s=v['seed']
            assert (v['key'],v['role'],v['seed'])==(k,roles[a],s)
            ls.append([(u*1000,l) for u,l in v['events']])
        events.append(ls)
base=np.array([value(e[0],1250) for e in events]).reshape(-1,3)
old={(v['policy'],v['map'],int(v['seed_index'])):v for v in csv.DictReader((g0/'per_trial.csv').open(encoding='utf-8-sig'))}
assert len(old)==1260
rows=[['policy','map','seed','group','fold','choice','cost_ms','hit','retained','net','gross','oracle','regret_pct']]
summary={};lines=['# 6H-G1 候选潜力预测','','沿用 6G 的 210 张地图和 2520 条轨迹。每图三个种子同折，按原生成批次分十折。每次用九折训练、一折预测。两条路由分别保持原池和时间。动态首轮只看 50 ms，决选只读取前两名追加试跑记录。并列最优计命中。','','G0 当前最短，G1 近期改善奖励，G2 停滞惩罚，G3 对数时间趋势外推，G4 岭回归预测剩余改善，G5 追加几何特征及角色交互。规则与参数见 plan.json 和脚本。','','扣除落选者时间、三次预测的中位耗时。按地图合并种子后计算路线缩短百分比，按规模与分布分层重采样一万次。区间仅反映当前折外预测的地图差异，未校正多重比较。','','|路线|方法|命中 %|首轮前二覆盖 %|平均遗憾 %|预测 ms 中位数|对固定 %|对 G0 %|95% 区间 %|','|---|---|---:|---:|---:|---:|---:|---:|---|']
ix=np.random.default_rng(6191).integers(10,size=(10000,10,21))
for tag in ['C8','D']:
    train=[];races=[]
    for i,e in enumerate(events):
        n=len(maps[i//3]);pool,t,u=cfg[tag][str(n)];pool=list(map(int,pool));u=u if tag=='D' else t
        b=1250-(len(pool)-2)*t-u
        obs={a:prefix(e[a],t) for a in pool}
        for a in pool:
            for cutoff in sorted({u,t}):
                ev=prefix(e[a],cutoff)
                train.append((i//63,feat(ev,a,n,cutoff,b),features[i//3],100*math.log(ev[-1][1]/value(e[a],b))))
        races.append((e,n,pool,t,u,b,obs))
    folds,X,P,Y=map(np.array,zip(*train));models={}
    for fold in range(10):
        mask=folds!=fold
        for m,data in [(4,X),(5,expand(X,P))]:models[fold,m]=fit(data[mask],Y[mask])
    for m in range(6):
        vals=[]
        for i,(e,n,pool,t,u,b,obs) in enumerate(races):
            model=models.get((i//63,m));x=maps[i//3];cost=[]
            for _ in range(3):
                start=time.perf_counter();p=geo(x) if m==5 else None
                pair=choose(m,obs,n,t,b,model,p)[:2]
                a=pair[0] if t==u else choose(m,{j:prefix(e[j],u) for j in pair},n,u,b,model,p)[0]
                cost.append((time.perf_counter()-start)*1000)
            ms=sorted(cost)[1];best=min(value(e[j],b) for j in pool);gross=value(e[a],b);net=value(e[a],b-ms)
            if m==0:
                o=old[tag,keys[i//3],i%3];assert int(o['pick'])==a and abs(float(o['selected'])-gross)<1e-8
            v=[ms,int(gross==best),int(min(value(e[j],b) for j in pair)==best),net,gross,best,100*(1-best/gross)]
            vals.append(v);rows.append([tag,keys[i//3],i%3,m,i//63,a,*v])
        ms,hit,retain,net,gross,best,regret=np.array(vals).T
        net=net.reshape(-1,3)
        if m==0:ref=net.copy()
        delta=lambda a,b:gain(a.mean(1),b.mean(1))
        d=delta(net,ref);lo,hi=np.percentile(d.reshape(10,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
        fix=delta(net,base).mean()
        summary[tag+str(m)]=dict(hit=hit.mean(),coverage=retain.mean(),regret=regret.mean(),ms=np.median(ms),fixed=fix,g0=d.mean(),lo=lo,hi=hi,folds=d.reshape(10,21).mean(1).tolist(),sizes=d.reshape(10,3,7).mean((0,2)).tolist(),seeds=gain(net,ref).mean(0).tolist())
        row=f'|{tag}|G{m}|{hit.mean()*100:.2f}|{retain.mean()*100:.2f}|{regret.mean():.4f}|{np.median(ms):.4f}|{fix:.4f}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|'
        print(row,flush=True);lines.append(row)
table(dest/'predictions.csv',rows);save(dest/'summary.json',summary)
lines+=['','平均遗憾为选择结果相对预算内最佳可挽回的路线百分比，命中率和遗憾按同一候选预算评估，不扣预测时间。G0 对照和固定 R0 对照均采用扣时后的结果。回放不模拟实际初始化共享、提前截止、未出解和调度成本。候选池曾依据同一批历史图筛选，不能替代新图独立确认。']
(dest/'6HG1实验报告.md').write_text('\n'.join(lines),encoding='utf8')
