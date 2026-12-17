import sys,time,math,random,warnings,os
from pathlib import Path
from bisect import bisect_right
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage6hdef as d
from stage6hdef import c,r,g,h,f,np,read,save,table,digest,fixed,roles,clock,gain,old
from stage6hc_pre import keys,src
out=src.parent/'20261216_阶段6HG2潜力预测与试跑预算'
out.mkdir(exist_ok=True)
cfg=read(d.out/'D_freeze.json')
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
def state(status,**kw):save(out/'state.json',dict(status=status,pid=os.getpid(),updated=time.strftime('%F %T'),**kw))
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

def init():
    maps={f'{tag}{i:02}_{n}_{t}':g.generate(n,t,1001000000+k*100000+i*1000+n+q) for k,(tag,count) in enumerate([('B',3),('C',2)]) for i in range(count) for n in ([600] if tag=='B' else [200,400,600]) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()};assert len(set(hashes.values()))==63
    for folder in [d.out,c.out,r.out,src,f.out]:assert not set(hashes.values()).intersection(read(folder/'protocol.json')['hashes'].values())
    files=[Path(__file__),Path(d.__file__),Path(c.__file__),Path(r.__file__),Path(h.__file__),Path(g.__file__),d.out/'D_freeze.json',c.out/'freeze.json']
    fixed(out/'protocol.json',dict(hashes=hashes,files={str(p):digest(p) for p in files},api=0,design='A 10 heldout map blocks 00/40/04/44, best mean net vs R0. B 21 TSP600 maps 3 seeds: G4 placement held fixed. 50/75/100 or 50 extended to first solution up to 100. Add 50 to finalists. Prefer >=95% all valid then highest mean gain vs 50, fallback max completeness. C 42 independent maps x 3 seeds. 1250ms. Exploratory. Screen vs fixed and addQ >=0.1%, lower bounds and seeds positive, >=95% complete. Assess D and C8 separately.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    return maps
def screen():
    train=[];races=[]
    for i,k in enumerate(keys):
        n=int(k.split('_')[1]);p,t,u=cfg[str(n)];p=list(map(int,p));b=1250-(len(p)-2)*t-u
        for j in range(3):
            e={}
            for a in p:
                v=read(src/k[0]/f'{k}_{j}_{a}.json')
                if a==0:s=v['seed']
                assert v['key']==k and v['seed']==s and v['role']==roles[a]
                e[a]=[(stamp*1000,l) for stamp,l in v['events']]
                for ms in (t,u):
                    ev=prefix(e[a],ms);train.append((i//21,feat(ev,a,n,ms,b),100*math.log(ev[-1][1]/value(e[a],b))))
            races.append((e,n,t,u,b))
    folds,X,Y=map(np.array,zip(*train));models=[fit(X[folds!=i],Y[folds!=i]) for i in range(10)]
    stats={};rows=[['map','seed','mode','winner','ms','length','fixed','hit','retained']]
    for mode in ['00','40','04','44']:
        vals=[]
        for i,(e,n,t,u,b) in enumerate(races):
            obs={a:prefix(v,t) for a,v in e.items()};cost=[];md=models[i//63]
            for _ in range(3):
                start=clock();pair=choose(int(mode[0]),obs,n,t,b,md,None)[:2]
                a=choose(int(mode[1]),{q:prefix(e[q],u) for q in pair},n,u,b,md,None)[0]
                cost.append(1000*(clock()-start))
            ms=sorted(cost)[1];best=min(value(v,b) for v in e.values())
            w=[value(e[a],b-ms),value(e[0],1250),value(e[a],b)==best,min(value(e[q],b) for q in pair)==best]
            vals.append(w);rows.append([keys[i//3],i%3,mode,a,ms,*w])
        l,base,hit,keep=np.array(vals).T;l=l.reshape(-1,3)
        if mode=='00':ref=l
        stats[mode]=dict(hit=hit.mean(),keep=keep.mean(),fixed=gain(l.mean(1),base.reshape(-1,3).mean(1)).mean(),vs00=d.contrast(l,ref))
    table(out/'A.csv',rows)
    mode=max(stats,key=lambda m:stats[m]['fixed']);w,b=fit(X,Y)
    fixed(out/'A_freeze.json',dict(mode=mode,stats=stats,w=w.tolist(),intercept=b))
    print('A',mode,flush=True)
def trial(x,s,arm,mode,model,rule):
    if arm in ('fixed','addQ','C8'):return c.trial(x,s,'final' if arm=='C8' else arm,old)
    if arm=='D':return d.dynamic(x,s,cfg)
    start=clock();deadline=start+1.25;n=len(x);pool,t,u=cfg[str(n)];extra=u-t
    policy=(rule if arm=='new' else arm) if n==600 else '50'
    ms=50 if policy=='extend' else int(policy)
    ids=list(map(int,pool));random.Random(s).shuffle(ids)
    first=None;states={};elapsed={};rounds=[];obs={};firstids=ids.copy();dec=0
    for step in range(2):
        for a in ids:
            t0=clock()
            if not step:
                z=c.shared(x,s,a,first)
                if first is None:
                    first=z;first.fullnear=first.near if first.near.shape[1]>=32 else first.d.argsort(1)[:,1:33]
                states[a]=z;elapsed[a]=0.;obs[a]=[]
            z=states[a];limit=min(deadline,t0+(extra if step else ms)/1000);last=0
            def advance(stop,once):
                nonlocal last
                while clock()+.85*last<stop:
                    tick=clock();l,path=z.step();now=clock();last=now-tick
                    if now<=stop and l<z.best():
                        z.events.append([now-start,l]);z.route=path;obs[a].append((elapsed[a]+1000*(now-t0),l))
                    if once and z.events:break
            advance(limit,False)
            if not step and policy=='extend' and not z.events:
                last=0;advance(min(deadline,t0+.1),True)
            elapsed[a]+=1000*(clock()-t0)
            rounds.append([a,z.best() if z.events else None,elapsed[a]])
        tick=clock()
        def score(a):
            if not obs[a]:return (1,0,a)
            q=100*math.log(states[a].best())
            if mode[step]=='4':
                budget=1250-(len(pool)-2)*ms-(ms+extra)
                q-=feat(obs[a],a,n,elapsed[a],budget)@model[0]+model[1]
            return (0,q,a)
        ids=sorted(ids,key=score)[:2];dec+=clock()-tick
    win=states[ids[0]];before=win.i;remaining=deadline-clock();win.run(start,deadline);wall=clock()-start
    return dict(seed=s,winner=win.a,rounds=rounds,decision=dec,before=before,steps=win.i,remaining=remaining,elapsed=wall,events=win.events,length=win.best(),route=win.route.tolist(),mode=mode,policy=policy,complete=all(q[1] is not None for q in rounds))
def run(tag,maps,rule):
    folder=out/tag;folder.mkdir(exist_ok=True)
    fr=read(out/'A_freeze.json');model=(np.array(fr['w']),fr['intercept'])
    arms=['50','75','100','extend'] if tag=='B' else ['fixed','addQ','C8','D','new']
    data=[(k,x) for k,x in maps.items() if k.startswith(tag)]
    z=np.empty((len(data),3,len(arms)));records=[['map','seed','arm','length','wall','remaining','complete','winner','warnings']];stats={a:[] for a in arms}
    for i,(key,x) in enumerate(data):
        order=arms.copy();random.Random(601+i).shuffle(order)
        for j in range(3):
            s=(1540000000 if tag=='B' else 1640000000)+(i*3+j)*30000
            for a in order[j:]+order[:j]:
                check();file=folder/f'{key}_{j}_{a}.json'
                if file.exists():v=read(file)
                else:
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter('once');v=trial(x,s,a,fr['mode'],model,rule)
                    v.update(key=key,arm=a,warnings=[str(q.message) for q in w])
                assert (v['key'],v['arm'],v['seed'])==(key,a,s)
                if 'mode' in v:
                    assert sorted(v['route'])==list(range(len(x)))
                    y=x[v['route']];assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
                    assert max(t for t,l in v['events'])<=1.25 and v['length']==min(l for t,l in v['events'])
                    complete=v['complete']
                else:
                    r.verify(v,x,s,a)
                    complete=all(q[1] is not None for q in v['rounds']) if a=='D' else all(q['length'] is not None for q in v['trials'])
                if not file.exists():check();save(file,v)
                z[i,j,arms.index(a)]=v['length'];stats[a].append([v['elapsed'],v['remaining'],complete])
                records.append([key,s,a,v['length'],v['elapsed'],v['remaining'],complete,v['winner'],len(v['warnings'])])
            state('running',stage=tag,completed=len(records)-1,total=z.size)
        print(time.strftime('%T'),tag,i+1,flush=True)
    table(out/(tag+'.csv'),records)
    res={}
    for i,a in enumerate(arms):
        wall,left,done=np.array(stats[a]).T
        res[a]=dict(wall=wall.mean()*1000,p95=np.percentile(wall,95)*1000,remaining=left.mean()*1000,complete=done.mean())
        if tag=='B':res[a]['gain']=gain(z[:,:,i].mean(1),z[:,:,0].mean(1)).mean()
        elif a!='new':res[a]['comparison']=d.contrast(z[:,:,-1],z[:,:,i])
    save(out/(tag+'_summary.json'),res);return res
def main():
    check();maps=init()
    if not (out/'A_freeze.json').exists():screen()
    fr=read(out/'A_freeze.json')
    x=g.generate(600,g.labels[0],1002000001);trial(x,778811,'extend',fr['mode'],(np.array(fr['w']),fr['intercept']),None)
    b=run('B',maps,None);ok=[a for a in b if b[a]['complete']>=.95]
    rule=max(ok,key=lambda a:b[a]['gain']) if ok else max(b,key=lambda a:b[a]['complete'])
    fixed(out/'B_freeze.json',dict(rule=rule))
    v=run('C',maps,rule)
    passed=bool(v['new']['complete']>=.95 and all(v[a]['comparison']['positive'] and v[a]['comparison']['avg']>=.1 for a in ['fixed','addQ']))
    lines=['# 6H-G2 潜力预测和试跑预算','','A 按地图分十折，模式两位依次表示首轮和决选，0 为当前最短，4 为 G4。选中 '+fr['mode']+'。','','|模式|相对固定改善 %|命中率 %|首轮覆盖率 %|','|---|---|---|---|']
    for a,q in fr['stats'].items():lines.append(f"|{a}|{q['fixed']:.4f}|{100*q['hit']:.2f}|{100*q['keep']:.2f}|")
    lines+=['','B 在 21 张 TSP600 新图上比较，选中 '+rule+'。extend 只对未出解者延长到首次有解，上限 100 ms。','','|首轮|全员有解 %|相对 50 ms 改善 %|','|---|---|---|']
    for a,q in b.items():lines.append(f"|{a}|{100*q['complete']:.2f}|{q['gain']:.4f}|")
    lines+=['','C 在 42 张新图上验证，先按图合并三个种子，再算平均路线缩短百分比。按规模和分布分层重采样。','','|参照|新方案改善 %|95% 区间 %|','|---|---|---|']
    for a in ['fixed','addQ','C8','D']:
        q=v[a]['comparison'];lines.append(f"|{a}|{q['avg']:.4f}|[{q['low']:.4f}, {q['high']:.4f}]|")
    lines+=['',f"新方案全员有解率 {v['new']['complete']:.2%}，平均返回时间 {v['new']['wall']:.2f} ms。探索门槛"+('通过' if passed else '未通过')+'。']
    (out/'6HG2实验报告.md').write_text('\n'.join(lines),encoding='utf8');state('completed',passed=passed)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        state('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
