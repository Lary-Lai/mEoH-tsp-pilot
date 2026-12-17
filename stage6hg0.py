import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6hc_pre import *
from scipy.stats import rankdata
dest=src.parent/'20261216_阶段6HG0误淘汰诊断'
dest.mkdir(exist_ok=True)
cfg={'C8':read(src.parent/'20261216_阶段6HC5至C8预试跑优化'/'freeze.json'),'D':read(src.parent/'20261216_阶段6HDEF动态路由与独立确认'/'D_freeze.json')}
save(dest/'design.json',dict(config=cfg,roles=roles,script=digest(Path(__file__)),data=digest(out/'replay.npz'),api=0))
ar=np.load(out/'replay.npz');assert list(ar['keys'])==keys
z=ar['z'];grid=ar['grid'].tolist();assert z.shape[:3]==(210,3,4)
def at(ms):return z[:,:,:,grid.index(ms)]
events=[]
for i,k in enumerate(keys):
 for j in range(3):
    ls=[]
    for a in range(4):
        v=read(src/k[0]/f'{k}_{j}_{a}.json')
        if not a:s=v['seed']
        assert (v['key'],v['role'],v['seed'],v['length'])==(k,roles[a],s,z[i,j,a,-1])
        ls.append([(t*1000,a,l) for t,l in v['events']])
    events.append(ls)
def rho(x,y):
    a=rankdata(x,axis=1);b=rankdata(y,axis=1)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return np.divide((a*b).sum(1),den,out=np.full(len(a),np.nan),where=den>0)
def gainmap(x,y):return gain(x.reshape(-1,3).mean(1),y.reshape(-1,3).mean(1))
def has(x,pair):return np.take_along_axis(x,pair,1).min(1)==x.min(1)
def order(x):return x.argsort(1,kind='stable')
def get(x,i):return x[np.arange(len(x)),i]
def pct(x):return 100*np.mean(x)
final=at(1250).reshape(-1,4);base=final[:,0];ref=ar['ref'].reshape(-1)
curve=[['ms','complete_n','hit_pct','top2_pct','rho','ever_changed_by_end_pct']]
for t in [10,25,50,75,100,125,150,200,250,300,400,500,750,1000,1250]:
    x=np.array([[min((l for u,a,l in ev if u<=t),default=np.inf) for ev in ls] for ls in events])
    ok=np.isfinite(x).all(1);x=x[ok];y=final[ok]
    if t in grid:assert np.array_equal(at(t).reshape(-1,4)[ok],x)
    curve.append([t,len(x),pct(has(y,order(x)[:,:1])),pct(has(y,order(x)[:,:2])),np.nanmean(rho(x,y)),pct(~has(y,order(x)[:,:1]))])
table(dest/'time.csv',curve)
raw=[['policy','map','seed_index','budget','pick','best1250','best_net','hit1250','hit_net','retained','rho','regret_pct','last_lead_change_ms','fixed','selected','pair_oracle','pool_oracle']]
byrole=[['policy','size','role','chosen','unique_best','missed_unique','missed_first_round']]
summary={}
for tag,conf in cfg.items():
    acc=[]
    for n,(pool,t,u) in conf.items():
        p=list(map(int,pool));mask=np.repeat([k.split('_')[1]==n for k in keys],3);idx=np.flatnonzero(mask)
        d=tag=='D';u=u if d else t;budget=1250-(len(p)-2)*t-u
        def subset(ms):return at(ms).reshape(-1,4)[mask][:,p]
        x=subset(t);y=subset(u);net=subset(budget);full=subset(1250)
        assert np.isfinite(x).all()
        pair=order(x)[:,:2]
        pick=np.array([min(q,key=lambda a:(y[i,a],a)) for i,q in enumerate(pair)])
        selected=get(net,pick);best=net.min(1);short=np.take_along_axis(net,pair,1).min(1)
        hit=selected==best;hitfull=get(full,pick)==full.min(1);keep=short==best
        corr=rho(x,full);loss=gain(best,selected)
        unique=(net==best[:,None]).sum(1)==1
        for j,a in enumerate(p):
            win=unique&(net[:,j]==best)
            byrole.append([tag,n,a,sum(pick==j),sum(win),sum(win&~hit),sum(win&~keep)])
        for i,l in enumerate(idx):
            costs={a:np.inf for a in p};leader=None;last=0
            for tm,a,v in sorted(e for a in p for e in events[l][a]):
                costs[a]=v
                if max(costs.values())==np.inf:continue
                w=min(costs,key=costs.get)
                if leader is not None and w!=leader:last=tm
                leader=w
            raw.append([tag,keys[l//3],l%3,budget,p[pick[i]],p[full[i].argmin()],p[net[i].argmin()],int(hitfull[i]),int(hit[i]),int(keep[i]),corr[i],loss[i],last,base[l],selected[i],short[i],best[i]])
        acc.extend(raw[-len(idx):])
    for n in ['200','400','600','all']:
        sub=[v for v in acc if n=='all' or v[1].split('_')[1]==n]
        hf,hit,keep,corr,loss,last,b0,sel,short,best=np.array([v[7:] for v in sub]).T
        selgain=gainmap(sel,b0);bg=gainmap(best,b0);sg=gainmap(short,b0)
        summary[tag+n]=dict(fullmiss=pct(1-hf),miss=pct(1-hit),miss1=pct(1-keep),miss2=pct(keep-hit),rho=np.nanmean(corr),loss=loss[hit==0].mean(),after150=pct(last>150),real=selgain.mean(),pair=sg.mean(),oracle=bg.mean(),gap=(bg-selgain).mean(),firstloss=(bg-sg).mean(),lastloss=(sg-selgain).mean())
table(dest/'per_trial.csv',raw);table(dest/'role.csv',byrole);save(dest/'summary.json',summary)
for k,v in summary.items():print(k,*[round(q,4) for q in v.values()])
print(curve[3:8]);print(curve[9:13])
lines=['# 6H-G0 预试跑路由误淘汰诊断','','使用 6G 的 210 张图、每图 3 个种子，四个角色共 2520 条历史轨迹。只作诊断。每个方案按规模采用原冻结配置。回放假设无损续算，忽略额外调度、共享计算和提前停止，不能直接视为实测。','','C8 按一次试跑选择。D 首轮保留两名，再按追加试跑结果选定。按全程 1250 ms 以及扣除其他候选占时后的可用时长分别判断赢家，并列最优均算命中。C8 的前二仅为假设保留。','','|方案与规模|全程选错 %|扣时选错 %|扣时最佳不在前二 %|早期与全程平均 Spearman|当前收益 %|前二理想收益 %|池内理想收益 %|','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,v in summary.items():lines.append('|'+k+'|'+'|'.join(f'{v[a]:.4f}' for a in ['fullmiss','miss','miss1','rho','real','pair','oracle'])+'|')
lines+=['','收益均相对全程 R0，先图内平均种子再逐图计算。理想收益使用事后成绩，是相同预算下的上限。时间表按四个候选全部有解的场次计算，10、25 ms 存在缺失。逐场文件中的最后换位时间从全员首次有解开始计，0 表示此后未换位。','','|时间 ms|可比较场次|最终第一命中 %|最终第一进入前二 %|平均排名相关|','|---|---:|---:|---:|---:|']
for t,count,a,b,corr,_ in curve[1:]:lines.append(f'|{t}|{count}|{a:.2f}|{b:.2f}|{corr:.3f}|')
(dest/'6HG0实验报告.md').write_text('\n'.join(lines),encoding='utf8')
