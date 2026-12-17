import sys,os,random,time,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage6hc58 as c
from stage6hc58 import r,g,h,f,np,read,save,table,digest,fixed,roles,clock,gain,hist
out=c.out.parent/'20261216_阶段6HDEF动态路由与独立确认'
out.mkdir(exist_ok=True)
old=read(c.out/'freeze.json')
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
def state(status,**kw):save(out/'state.json',dict(status=status,pid=os.getpid(),updated=time.strftime('%F %T'),**kw))
def init():
    maps={f'{tag}{i:02}_{n}_{t}':g.generate(n,t,991000000+k*100000+i*1000+j*100+q) for k,(tag,count) in enumerate([('E',2),('F',4)]) for i in range(count) for j,n in enumerate([200,400,600]) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()};assert len(set(hashes.values()))==126
    for folder in [c.out,r.out,r.prev,f.out]:assert not set(hashes.values()).intersection(read(folder/'protocol.json')['hashes'].values())
    files=[Path(__file__),Path(c.__file__),Path(r.__file__),Path(h.__file__),Path(f.__file__),Path(g.__file__),c.out/'freeze.json',hist/'replay.npz',f.out/'freeze.json']
    fixed(out/'protocol.json',dict(hashes=hashes,files={str(p):digest(p) for p in files},roles=roles,api=0,design='D 6G replay top2 after 50ms then 100 or 150ms cumulative. Per size highest net vs R0 complete >=95%. E 42 paired maps 3 seeds, dynamic replaces C8 only if lower 95%>0 vs C8 and all seed means positive and complete>=95%. F 84 fresh maps both policies and both references, only nominee primary. Require >=0.10% and positive 95% lower and seed means vs fixed and addQ and complete>=95%. Budget 1250ms.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    return maps
def screen():
    ar=np.load(hist/'replay.npz');grid=ar['grid'].tolist();z=ar['z'];keys=ar['keys']
    rows=[['size','pool','first','second_total','net','complete','hit']];conf={}
    for n in ['200','400','600']:
        d=z[[k.split('_')[1]==n for k in keys]];base=d[:,:,0,-1].mean(1);scores=[]
        for name in ['012','013','023','0123']:
            p=list(map(int,name))
            for t in [100,150]:
                cutoff=1250-(len(p)-2)*50-t
                if cutoff not in grid:continue
                early=d[:,:,p,grid.index(50)];pair=early.argsort(axis=2,kind='stable')[:,:,:2]
                late=d[:,:,p,grid.index(t)]
                a=np.take_along_axis(pair,np.take_along_axis(late,pair,2).argmin(2)[:,:,None],2)
                take=lambda v:np.take_along_axis(v,a,2)[:,:,0]
                net=take(d[:,:,p,grid.index(cutoff)])
                last=d[:,:,p,-1];hit=(take(last)==last.min(2)).mean()
                avg=gain(net.mean(1),base).mean();complete=np.isfinite(early).all(2).mean()
                rows.append([n,name,50,t,avg,complete,hit])
                if complete>=.95:scores.append((avg,hit,name,t))
        avg,hit,name,t=max(scores);conf[n]=[name,50,t]
    table(out/'D.csv',rows);fixed(out/'D_freeze.json',conf);return conf
def dynamic(x,s,conf):
    start=clock();end=start+1.25;pool,t1,t2=conf[str(len(x))]
    order=list(map(int,pool));random.Random(s).shuffle(order)
    states={};logs=[];first=None;dec=0.;rounds=[]
    for ids,ms in [(order,t1),(None,t2-t1)]:
        if ids is None:ids=pair
        for a in ids:
            t=clock()
            if a not in states:
                z=c.shared(x,s,a,first)
                if first is None:
                    first=z;first.fullnear=first.near if first.near.shape[1]>=32 else first.d.argsort(1)[:,1:33]
                states[a]=z
            z=states[a];limit=min(t+ms/1000,end);last=0.
            while clock()+last*.85<limit:
                u=clock();l,path=z.step();now=clock();last=now-u
                if now<=limit and l<z.best():z.events.append([now-start,l]);z.route=path
            rounds.append([a,z.best() if z.events else None,clock()-t])
        u=clock();pair=sorted(ids,key=lambda i:(states[i].best(),i))[:2];dec+=clock()-u
    win=states[pair[0]]
    for a,z in states.items():logs.append(dict(a=a,setup=z.setup,length=z.best() if z.events else None,steps=z.i))
    before=win.i;remaining=end-clock();win.run(start,end);elapsed=clock()-start
    return dict(seed=s,arm='dynamic',winner=win.a,trials=logs,rounds=rounds,decision=dec,before=before,steps=win.i,remaining=remaining,elapsed=elapsed,events=win.events,length=win.best(),route=win.route.tolist())
arms=['fixed','addQ','C8','dynamic']
def contrast(x,y):
    d=gain(x.mean(1),y.mean(1));seeds=gain(x,y).mean(0);nr=len(x)//21
    ix=np.random.default_rng(6189).integers(nr,size=(10000,nr,21))
    lo,hi=np.percentile(d.reshape(nr,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
    return dict(avg=d.mean(),low=lo,high=hi,seeds=seeds.tolist(),sizes=d.reshape(nr,3,7).mean((0,2)).tolist(),positive=bool(lo>0 and min(seeds)>0))
def run(tag,maps,conf):
    folder=out/tag;folder.mkdir(exist_ok=True)
    data=[(k,x) for k,x in maps.items() if k.startswith(tag)]
    rows=[['map','seed','arm','length','elapsed','remaining','complete','winner','warnings']]
    z=np.zeros((len(data),3,4));metrics={a:[] for a in arms}
    for i,(key,x) in enumerate(data):
        order=arms.copy();random.Random(921+i).shuffle(order)
        for j in range(3):
            s=(1340000000 if tag=='E' else 1440000000)+(i*3+j)*30000
            for a in order[j:]+order[:j]:
                check();file=folder/f'{key}_{j}_{a}.json'
                if file.exists():v=read(file)
                else:
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter('once');v=dynamic(x,s,conf) if a=='dynamic' else c.trial(x,s,'final' if a=='C8' else a,old)
                    v.update(arm=a,key=key,warnings=[str(e.message) for e in w])
                assert v['key']==key;r.verify(v,x,s,a)
                if not file.exists():check();save(file,v)
                z[i,j,arms.index(a)]=v['length']
                complete=all(q['length'] is not None for q in v['trials'])
                if a=='dynamic':complete=all(q[1] is not None for q in v['rounds'])
                m=[v['elapsed'],v['remaining'],complete];metrics[a].append(m);rows.append([key,s,a,v['length'],*m,v['winner'],len(v['warnings'])])
            state('running',stage=tag,completed=len(rows)-1,total=z.size)
        print(time.strftime('%T'),tag,i+1,flush=True)
    table(out/(tag+'.csv'),rows);stats={}
    for a,v in metrics.items():
        wall,left,complete=np.array(v).T
        stats[a]=dict(wall=wall.mean()*1000,p95=np.percentile(wall,95)*1000,remaining=left.mean()*1000,complete=complete.mean())
    for i,j in [(2,0),(2,1),(3,0),(3,1),(3,2)]:stats[arms[i]+'_'+arms[j]]=contrast(z[:,:,i],z[:,:,j])
    save(out/(tag+'_summary.json'),stats);return stats
def main():
    check();maps=init();conf=screen()
    x=g.generate(400,g.labels[0],999000001)
    v=dynamic(x,711100,conf);r.verify(v,x,711100,'dynamic')
    e=run('E',maps,conf)
    pick='dynamic' if e['dynamic_C8']['positive'] and e['dynamic']['complete']>=.95 else 'C8'
    fixed(out/'F_freeze.json',dict(primary=pick))
    v=run('F',maps,conf)
    ok=bool(v[pick]['complete']>=.95 and all(v[pick+'_'+a]['positive'] and v[pick+'_'+a]['avg']>=.1 for a in arms[:2]))
    lines=['# 6H-D 至 F 角色路由实验','','D 在历史轨迹上筛选，按规模冻结首轮候选、每人首轮和两名晋级者累计毫秒。',str(conf),'','E 用 42 张图选方案，F 用另 84 张图确认。每图三个种子合并后计算平均路线缩短比例。95% 区间按规模和分布分层重采样一万次。正数为左侧算法路线更短。','','|阶段|对照|改善 %|95% 区间 %|各种子 %|200 / 400 / 600 %|','|---|---|---|---|---|---|']
    fmt=lambda a:', '.join(f'{x:.4f}' for x in a)
    for tag,d in [('E',e),('F',v)]:
        for k,m in d.items():
            if 'avg' in m:lines.append(f"|{tag}|{k}|{m['avg']:.4f}|[{m['low']:.4f}, {m['high']:.4f}]|{fmt(m['seeds'])}|{fmt(m['sizes'])}|")
    lines+=['',f'F 主方案为 {pick}，验收'+('通过' if ok else '未通过')+'。两组参照均需平均改善至少 0.10%，区间下界和三个种子均为正，试跑完成率至少 95%。固定参照为 R0，addQ 为原三角色路由。','', 'F 阶段仅使用 1250 ms 内完成的结果，最后一轮可推迟返回。']+[f"- {a} 平均 {v[a]['wall']:.2f} ms，P95 {v[a]['p95']:.2f} ms，完成率 {v[a]['complete']:.2%}。" for a in arms]
    (out/'6HDEF实验报告.md').write_text('\n'.join(lines),encoding='utf8');state('completed',primary=pick,passed=ok)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        state('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
