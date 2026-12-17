import sys,os,time,random,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6hc4_resume import run as r,reliable as save
from stage6hc_pre import pools,out as hist
from stage6hc4 import g,h,f,np,read,table,digest,fixed,roles,clock,gain
out=r.out.parent/'20261216_阶段6HC5至C8预试跑优化'
out.mkdir(exist_ok=True)
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
def state(status,**kw):save(out/'state.json',dict(status=status,pid=os.getpid(),updated=time.strftime('%F %T'),**kw))
def shared(x,s,a,first):
    if first is None:return r.Runner(a,x,s)
    z=r.Runner.__new__(r.Runner);z.x=x;z.a=a;z.s=s;z.i=0;z.events=[];z.rule=m=h.cfg[roles[a]]
    t=clock();z.d=d=first.d;z.near=first.fullnear[:,:m['width']]
    k=m['rank'];scale=np.maximum(np.partition(d,k,axis=1)[:,k],1e-10)
    z.w=d/scale[None,:]**m['power']
    z.w*=1+m['mismatch']*np.abs(scale[:,None]-scale[None,:])/(scale[:,None]+scale[None,:])
    z.setup=[0,0,clock()-t];return z
def trial(x,s,arm,conf):
    if arm in ['pre3','pre4','fixed','addQ']:return r.trial(x,s,arm)
    start=clock();end=start+1.25
    if arm=='final':pool,ms,guard=conf[str(len(x))]
    else:pool,ms,guard=('023' if arm.endswith('3') else '0123'),150,arm.startswith('guard')
    order=list(map(int,pool));random.Random(s).shuffle(order)
    states={};logs=[];first=None
    for a in order:
        t=clock();z=shared(x,s,a,first)
        if first is None:
            first=z
            first.fullnear=first.near if first.near.shape[1]>=32 else first.d.argsort(1)[:,1:33]
            z.near=first.near[:,:z.rule['width']]
        limit=min(t+ms/1000,end);last=0
        while clock()+(last*.85 if guard else 0)<limit:
            u=clock();l,path=z.step();now=clock();last=now-u
            if now<=limit and l<z.best():z.events.append([now-start,l]);z.route=path
        states[a]=z;logs.append(dict(a=a,setup=z.setup,length=z.best() if z.events else None,elapsed=clock()-t,steps=z.i))
    u=clock();win=min(states.values(),key=lambda z:(z.best(),z.a));decision=clock()-u
    before=win.i;remaining=end-clock();win.run(start,end);elapsed=clock()-start
    return dict(seed=s,arm=arm,winner=win.a,trials=logs,decision=decision,before=before,steps=win.i,remaining=remaining,elapsed=elapsed,events=win.events,length=win.best(),route=win.route.tolist())
def run(tag,maps,arms,seeds,conf):
    folder=out/tag;folder.mkdir(exist_ok=True)
    rows=[['map','seed','arm','length','elapsed','remaining','setup','complete','winner','warnings']]
    z=np.zeros((len(maps),seeds,len(arms)));metrics={a:[] for a in arms}
    for i,(key,x) in enumerate(maps.items()):
        order=arms.copy();random.Random(712+i).shuffle(order)
        for j in range(seeds):
            s=(1110000000 if tag=='C5' else 1240000000)+(i*3+j)*30000
            for a in (order if not j else order[::-1] if j==1 else order[2:]+order[:2]):
                check();file=folder/f'{key}_{j}_{a}.json'
                if file.exists():v=read(file)
                else:
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter('once');v=trial(x,s,a,conf)
                    v.update(key=key,warnings=[str(e.message) for e in w])
                assert v['key']==key;r.verify(v,x,s,a)
                if not file.exists():check();save(file,v)
                z[i,j,arms.index(a)]=v['length']
                q=v['trials'];setup=sum(sum(e['setup']) for e in q) if q else sum(v['setup'])
                m=[v['elapsed'],v['remaining'],setup,all(e['length'] is not None for e in q)]
                metrics[a].append(m);rows.append([key,s,a,v['length'],*m,v['winner'],len(v['warnings'])])
            state('running',stage=tag,completed=len(rows)-1,total=z.size)
        print(time.strftime('%T'),tag,i+1,flush=True)
    table(out/(tag+'.csv'),rows)
    stats={}
    for a,v in metrics.items():
        elapsed,remaining,setup,complete=np.array(v).T
        stats[a]=dict(wall=elapsed.mean()*1000,p95=np.percentile(elapsed,95)*1000,remaining=remaining.mean()*1000,setup=setup.mean()*1000,complete=complete.mean())
    return z,stats
def screen(guard):
    ar=np.load(hist/'replay.npz');grid=ar['grid'].tolist();z=ar['z'];keys=ar['keys']
    rows=[['size','pool','ms','net','complete','hit']];conf={};lines=[]
    for n in ['200','400','600']:
        d=z[[k.split('_')[1]==n for k in keys]];base=d[:,:,0,-1].mean(1)
        scores=[]
        for p in pools:
            for t in [50,100,150]:
                early=d[:,:,p,grid.index(t)];a=early.argmin(2)
                take=lambda v:np.take_along_axis(v,a[:,:,None],axis=2)[:,:,0]
                net=take(d[:,:,p,grid.index(1250-(len(p)-1)*t)])
                last=d[:,:,p,-1];hit=(take(last)==last.min(2)).mean()
                avg=gain(net.mean(1),base).mean();complete=np.isfinite(early).all(2).mean()
                name=''.join(map(str,p));rows.append([n,name,t,avg,complete,hit])
                if complete>=.95:scores.append((avg,hit,name,t))
        old=max(v for v in scores if v[2]=='023');best=max(scores)
        conf[n]=[best[2],best[3],guard]
        lines.append(f'|{n}|{old[3]}|{old[0]:.4f}|{best[2]}|{best[3]}|{best[0]:.4f}|')
    table(out/'C6_C7.csv',rows);fixed(out/'freeze.json',conf)
    return conf,lines
def main():
    check()
    maps={f'V{i:02}_{n}_{t}':g.generate(n,t,981000000+i*1000+j*100+q) for i in range(4) for j,n in enumerate([200,400,600]) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()};assert len(set(hashes.values()))==84
    for folder in [r.out,r.prev,f.out]:assert not set(hashes.values()).intersection(read(folder/'protocol.json')['hashes'].values())
    fixed(out/'protocol.json',dict(hashes=hashes,files={str(p):digest(p) for p in [Path(__file__),Path(r.__file__),Path(h.__file__),Path(f.__file__),hist/'replay.npz',f.out/'freeze.json']},roles=roles,api=0,design='C5 first 21 C4 maps, 2 matched seeds. Use guard if both pools full >=95%, remaining up and mean paired gain vs shared >=0. C6/7 offline 6G 210 maps, best net by size from 7 pools x 50/100/150, complete >=95%, hit tie break. C8 84 new maps 3 seeds. Both fixed and addQ gains >=0.10%, positive lower bounds and seeds, >=95% complete. Original pre3 secondary.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    with np.load(r.out/'cases.npz') as ar:dev={k:ar[k] for k in ar.files[:21]}
    for x in list(dev.values())[::7]:
        first=r.Runner(0,x,72);first.fullnear=first.near
        for a in range(4):
            z=shared(x,72,a,first);w=r.Runner(a,x,72)
            assert np.array_equal(z.near,w.near) and np.array_equal(z.w,w.w) and z.step()[0]==w.step()[0]
    arms=['pre3','share3','guard3','pre4','share4','guard4']
    z,m=run('C5',dev,arms,2,None)
    diff=lambda j,i:gain(z[:,:,j].mean(1),z[:,:,i].mean(1)).mean()
    guard=bool(all(m['guard'+k]['complete']>=.95 and m['guard'+k]['remaining']>m['share'+k]['remaining'] for k in '34') and diff(2,1)+diff(5,4)>=0)
    lines=['# 6H-C5 至 C8 预试跑优化','','## C5 同图同种子实测','','pre 为原版，share 共用距离和近邻，guard 还根据上一轮耗时提前停止试跑。正值表示路线缩短。','','|方案|初始化 ms|剩余 ms|相对同数量原版 %|','|---|---:|---:|---:|']
    for i,a in enumerate(arms):lines.append(f"|{a}|{m[a]['setup']:.2f}|{m[a]['remaining']:.2f}|{diff(i,3*(i//3)):.4f}|")
    save(out/'C5_summary.json',m)
    conf,screenlines=screen(guard)
    lines+=['','采用提前停止规则' if guard else '保留原试跑截止规则。','','## C6 与 C7 历史回放','','沿用 6G 历史轨迹，按规模筛时长和组合。回放没有模拟共享开销或边界变化，仅用于提名。角色数字对应 6G 中 R0 至 R3。','','|规模|023 每人 ms|相对固定改善 %|入选组合|每人 ms|相对固定改善 %|','|---|---|---|---|---|---|']+screenlines
    (out/'C5-C7.md').write_text('\n'.join(lines),encoding='utf8')
    arms=['fixed','addQ','pre3','final']
    z,m=run('C8',maps,arms,3,conf)
    ix=np.random.default_rng(6188).integers(4,size=(10000,4,21));passed=m['final']['complete']>=.95
    lines+=['','## C8 冻结后新图实测','','每图平均三个种子后计算路线缩短比例，按规模和分布分层重采样一万次。','','|对照|改善 %|95% 区间 %|各种子 %|各规模 %|','|---|---|---|---|---|']
    for j,a in enumerate(arms[:3]):
        x=z[:,:,3];y=z[:,:,j];d=gain(x.mean(1),y.mean(1));s=gain(x,y).mean(0)
        lo,hi=np.percentile(d.reshape(4,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5]);sizes=d.reshape(4,3,7).mean((0,2))
        if j<2:passed=passed and d.mean()>=.1 and lo>0 and min(s)>0
        m['vs_'+a]=dict(avg=d.mean(),low=lo,high=hi,seeds=s.tolist(),sizes=sizes.tolist())
        fmt=lambda v:', '.join(f'{w:.4f}' for w in v)
        lines.append(f'|{a}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|{fmt(s)}|{fmt(sizes)}|')
    lines+=['','质量门槛'+('通过' if passed else '未通过')+'。只接受 1250 ms 内的结果，最后一轮可推迟返回。','']+[f"- {a} 平均 {m[a]['wall']:.2f} ms，P95 {m[a]['p95']:.2f} ms。" for a in arms]
    save(out/'summary.json',m);(out/'6HC5-C8实验报告.md').write_text('\n'.join(lines),encoding='utf8');state('completed',passed=bool(passed))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        state('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise

