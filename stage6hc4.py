import sys,os,time,random,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6g import f,g,h,b,np,roles,read,save,table,digest,fixed,gain,out as prev
from time import perf_counter as clock
out=prev.parent/'20261216_阶段6HC4预试跑真实计时'
raw=out/'raw';raw.mkdir(parents=True,exist_ok=True)
arms=['fixed','addQ','pre3','pre4']
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
class Runner:
    def __init__(self,a,x,s):
        self.a=a;self.x=x;self.s=s;self.i=0;self.events=[]
        self.rule=r=h.cfg[roles[a]]
        t=clock();self.d=d=h.cdist(x,x);u=clock()
        self.near=d.argsort(1)[:,1:1+r['width']];v=clock()
        k=r['rank'];scale=np.maximum(np.partition(d,k,axis=1)[:,k],1e-10)
        self.w=d/scale[None,:]**r['power']
        self.w*=1+r['mismatch']*np.abs(scale[:,None]-scale[None,:])/(scale[:,None]+scale[None,:])
        self.setup=[u-t,v-u,clock()-v]
    def step(self):
        seed=self.s+self.i;self.i+=1
        rule=self.rule
        op=rule['alternate'] if self.i%rule['period']==0 else rule['base']
        if op=='split':r=g.build(2,self.x,self.w,seed)
        elif op=='bridge':r=g.bridge(self.x,self.w,seed)
        else:r=b.construct(op,self.x,self.w,seed)
        for _ in range(rule['passes']):r=g.polish(r,self.d,self.near)
        if rule['repair']:r=b.improve('radius_relocate',r,self.d,self.near)
        return self.d[r,np.roll(r,-1)].sum(),r
    def run(self,start,end):
        while clock()<end:
            l,r=self.step();t=clock()
            if t<=end and (not self.events or l<self.events[-1][1]):
                self.route=r;self.events.append([t-start,l])
    def best(self):return self.events[-1][1] if self.events else float('inf')
def trial(x,s,arm):
    start=clock();deadline=start+1.25
    logs=[];decision=resume=gap=0.;order=[]
    if arm in arms[:2]:
        a=0 if arm=='fixed' else roles.index(f.choose(x,arm));decision=clock()-start
        win=Runner(a,x,s)
    else:
        order=[0,2,3] if arm=='pre3' else list(range(4))
        random.Random(s).shuffle(order);states={}
        for a in order:
            t=clock();r=Runner(a,x,s);r.run(start,min(t+.15,deadline))
            u=clock();states[a]=r;savecost=clock()-u
            logs.append(dict(a=a,setup=r.setup,first=r.events[0][0]+start-t if r.events else None,length=r.best() if r.events else None,steps=r.i,elapsed=u-t,save_s=savecost))
        t=clock();rank=sorted(order,key=lambda a:(states[a].best(),a))
        if np.isfinite(states[rank[1]].best()):gap=states[rank[1]].best()-states[rank[0]].best()
        else:gap=None
        u=clock();win=states[rank[0]];resume=clock()-u;decision=u-t
    before=win.i;remaining=deadline-clock();win.run(start,deadline);wall=clock()-start
    return dict(arm=arm,seed=s,winner=win.a,setup=win.setup,order=order,trials=logs,gap=gap,decision=decision,resume=resume,before=before,steps=win.i,remaining=remaining,elapsed=wall,over=max(0,wall-1.25),events=win.events,length=win.best(),route=win.route.tolist())
def verify(v,x,s,a):
    assert v['arm']==a and v['seed']==s and sorted(v['route'])==list(range(len(x)))
    y=x[v['route']];assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
    assert max(t for t,l in v['events'])<=1.25 and min(l for t,l in v['events'])==v['length']
    if v['trials']:
        q={r['a']:r for r in v['trials']}
        assert v['winner']==min(q,key=lambda i:(q[i]['length'] or np.inf,i))
        assert v['before']==q[v['winner']]['steps'] and v['steps']>=v['before']
def init():
    maps={f'M{i:02}_{n}_{t}':g.generate(n,t,971000000+i*1000+j*100+q) for i in range(6) for j,n in enumerate([200,400,600]) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==126
    for folder in [prev,f.out]:
        assert not set(hashes.values()).intersection(read(folder/'protocol.json')['hashes'].values())
    files=[Path(__file__),Path(h.__file__),Path(g.__file__),Path(b.__file__),Path(f.__file__),f.out/'freeze.json']
    fixed(out/'protocol.json',dict(hashes=hashes,files={str(p):digest(p) for p in files},roles=roles,api=0,design='126 new maps x 3 paired seeds. Serial 150ms per role incl setup. Resume winner in memory, discard late iterations, all wall time charged, report last iteration overrun. Primary 023 secondary 0123. Both against fixed and addQ: >=0.1% gains, positive stratified lower bounds and seed means, >=95% complete. Exploratory.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    return maps
def warm():
    x=g.generate(200,g.labels[0],979000001)
    for a in range(4):
        r=Runner(a,x,720100);u=[r.step()[0] for _ in range(2)]
        states={a:r};r=states[a];u.extend(r.step()[0] for _ in range(2))
        w=Runner(a,x,720100);assert u==[w.step()[0] for _ in range(4)]
    for a in arms:
        v=trial(x,720100,a);verify(v,x,720100,a)
        print(a,v['winner'],v['before'],v['steps'],v['elapsed'],flush=True)
def report(z,stats):
    ix=np.random.default_rng(6184).integers(6,size=(10000,6,21))
    lines=['# 6H-C4 预试跑真实计时','','每图合并三个种子，再平均路线缩短百分比。95% 区间按规模与分布分层重采样。固定三候选为主分析，四候选为探索对照。','','|方案|对照|缩短 %|95% 区间 %|三个种子 %|','|---|---|---|---|---|']
    results={}
    for i,a in enumerate(arms):
        vs=stats[a];wall=np.array([v['elapsed'] for v in vs])
        complete=np.mean([all(r['length'] is not None for r in v['trials']) for v in vs])
        results[a]=m=dict(complete=complete,mean=wall.mean(),p95=np.percentile(wall,95),maximum=wall.max())
        if i<2:continue
        passed=complete>=.95
        for j in [0,1]:
            x=z[:,:,i];y=z[:,:,j];d=gain(x.mean(1),y.mean(1));s=gain(x,y).mean(0)
            lo,hi=np.percentile(d.reshape(6,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
            m[arms[j]]=dict(avg=d.mean(),low=lo,high=hi,seeds=s.tolist(),sizes=d.reshape(6,3,7).mean((0,2)).tolist())
            passed=passed and d.mean()>=.1 and lo>0 and s.min()>0
            lines.append(f'|{a}|{arms[j]}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|'+', '.join(f'{t:.4f}' for t in s)+'|')
        m['passed']=bool(passed)
    lines+=['','只接受 1250 毫秒内完成的结果，最后一次迭代可能推迟返回。']
    for a,m in results.items():lines.append(f"- {a} 平均 {m['mean']*1000:.2f} ms，P95 {m['p95']*1000:.2f} ms，最大 {m['maximum']*1000:.2f} ms。"+(f" 全部有解 {m['complete']:.2%}，质量门槛"+('通过' if m['passed'] else '未通过') if 'passed' in m else ''))
    save(out/'summary.json',results);(out/'6HC4实验报告.md').write_text('\n'.join(lines),encoding='utf8')
def state(status,**kw):save(out/'state.json',dict(status=status,pid=os.getpid(),updated=time.strftime('%F %T'),total=1512,**kw))
def main():
    check();maps=init();warm();stats={a:[] for a in arms};z=np.empty((126,3,4))
    cols=['seed','arm','winner','length','elapsed','over','decision','resume','remaining','gap','before','steps']
    rows=[['map']+cols]
    for i,(k,x) in enumerate(maps.items()):
        order=arms.copy();random.Random(184+i).shuffle(order)
        for j in range(3):
            s=1110000000+(i*3+j)*30000
            for a in order[j:]+order[:j]:
                check();file=raw/f'{k}_{j}_{a}.json'
                if file.exists():v=read(file)
                else:
                    with warnings.catch_warnings(record=True) as log:
                        warnings.simplefilter('once');v=trial(x,s,a)
                    v.update(key=k,warnings=[str(w.message) for w in log])
                verify(v,x,s,a);assert v['key']==k
                if not file.exists():check();save(file,v)
                stats[a].append(v);z[i,j,arms.index(a)]=v['length'];rows.append([k]+[v[col] for col in cols])
            state('running',completed=len(rows)-1,map=k)
        print(time.strftime('%T'),i+1,k,flush=True)
    table(out/'per_seed.csv',rows);report(z,stats);state('completed',completed=1512)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        state('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e),completed=len(list(raw.glob('*.json'))));raise
