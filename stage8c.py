import sys,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage7b_verified as b
from stage7b_verified import g,np,read,save,table,digest,fixed,gain
src=b.out;out=src.parent.parent/'20261217_阶段8C跨规模与自适应路由'
out.mkdir(exist_ok=True);b.out=out
b.base={**b.base,'100':b.base['200'],'800':['0123',180,True],'1000':['0123',180,True]}
m=read(src/'E_freeze.json')['nominations']['meoh1']['rule']
main={'R0':b.h.cfg[b.roles[0]],'M':m,'C8':None,'C8M':m}
variants={'M':m,'rank8':dict(m,rank=8),'rank16':dict(m,rank=16),'rank32':dict(m,rank=32),'penalty0':dict(m,mismatch=0),'penalty40':dict(m,mismatch=.4),'split3':dict(m,base='split3'),'double':dict(m,alternate='double_end')}
sizes=[100,200,400,600,800,1000]
def init():
    maps={f'{t}{i:02}_{n}_{l}':g.generate(n,l,1111000000+100000*k+i*10000+j*100+q) for k,t in enumerate('ABC') for i in range(2 if t=='B' else 3) for j,n in enumerate([200,400,600] if t=='B' else sizes) for q,l in enumerate(g.labels)}
    fp={k:g.p.base.fingerprint(x) for k,x in maps.items()};assert len(set(fp.values()))==294
    for tag in 'BDE':assert not set(fp.values()).intersection(read(src/f'maps_{tag}.json').values())
    for p in list(out.parent.glob('*阶段8[AB]*/plan.json'))+list(out.parent.glob('20261216_阶段6*/protocol.json')):assert not set(fp.values()).intersection(read(p).get('hashes',{}).values())
    files=[Path(__file__),Path(b.__file__),Path(b.c.__file__),Path(b.r.__file__),Path(b.h.__file__),Path(g.__file__),src/'E_freeze.json']
    fixed(out/'plan.json',dict(files={str(p):digest(p) for p in files},hashes=fp,api=0,policy=b.base,main=main,variants=variants,design='A 126 maps across six sizes. B 42 distinct maps at 200/400/600 exploratory one-factor variants. C 126 new maps, fixed lookup trained only on A. Use C8M per size only if A gain vs M positive, >=2 seed gains positive and >=95% races all valid; else M. C replay exact selected arm by size, no additional solve, table dispatch cost excluded. Require >=0.10%, lower bound >0 and all seed gains positive vs both M and C8M. All solves 1250 ms.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    return maps
def compare(x,y,ns):
    v=gain(x.mean(1),y.mean(1));nr=len(v)//(7*ns);w=ns*7
    ix=np.random.default_rng(8127).integers(nr,size=(10000,nr,w))
    lo,hi=np.percentile(v.reshape(nr,w)[ix,np.arange(w)].mean((1,2)),[2.5,97.5])
    s=gain(x,y).mean(0)
    return dict(avg=v.mean(),low=lo,high=hi,seeds=s.tolist(),passed=bool(v.mean()>=.1 and lo>0 and s.min()>0))
def mainrun():
    b.check();maps=init()
    lines=['# 8C 跨规模与路由验证','','路线缩短百分比为正表示左侧更好。每图合并三种子，按规模和分布分层重采样一万次。100 城市使用 200 配置，800 与 1000 城市每名试跑 180 ms，均为扩展版本。B 为探索性单因素对照。C 只按规模查表，复用同图相同策略的真实成绩，不计查表开销。']
    total=0
    for t in 'ABC':
        ns=[200,400,600] if t=='B' else sizes
        arms=main if t=='A' else variants if t=='B' else {'M':m,'C8M':m}
        data=[(k,x) for k,x in maps.items() if k.startswith(t)]
        N=np.array([len(x) for k,x in data]);z={a:np.zeros((len(data),3)) for a in arms};complete={a:np.zeros_like(v) for a,v in z.items()}
        rows=[['map','seed','arm','length','elapsed','winner','all_valid','warnings']]
        for i,(k,x) in enumerate(data):
            order=list(arms);random.Random(883+i).shuffle(order)
            for j in range(3):
                s=1160000000+'ABC'.index(t)*20000000+(i*3+j)*30000
                for a in order[j:]+order[:j]:
                    routed=a in ['C8','C8M']
                    v=b.unit(t,k,x,s,a,arms[a] if routed else None,None if routed else arms[a])
                    if routed:b.r.verify(v,x,s,a)
                    z[a][i,j]=v['length'];complete[a][i,j]=all(q['length'] is not None for q in v.get('trials',[]))
                    rows.append([k,s,a,v['length'],v['elapsed'],v.get('winner',-1),complete[a][i,j],len(v['warnings'])]);total+=1
                b.status(t,completed=total,total=3276,map=k,phase_done=len(rows)-1,phase_total=len(data)*3*len(arms))
            print(time.strftime('%T'),t,i+1,k,flush=True)
        table(out/f'{t}.csv',rows)
        if t=='A':
            policy={}
            for n in ns:
                sel=N==n;q=compare(z['C8M'][sel],z['M'][sel],1)
                policy[str(n)]='C8M' if q['avg']>0 and sum(x>0 for x in q['seeds'])>=2 and complete['C8M'][sel].mean()>=.95 else 'M'
            fixed(out/'frozen_policy.json',policy);lines+=['','按 A 冻结的策略 '+str(policy)]
            pairs=[('M','R0'),('M','C8'),('C8M','M'),('C8M','C8')]
        elif t=='B':pairs=[('M',a) for a in arms if a!='M']
        else:
            z['adaptive']=np.array([z[policy[str(n)]][i] for i,n in enumerate(N)])
            pairs=[('adaptive','M'),('adaptive','C8M'),('C8M','M')]
        metrics={a:{str(n):arr[N==n].mean() for n in ns} for a,arr in complete.items()}
        results={};lines+=['','## 8C-'+t,'','|比较|总体 %|95% 区间 %|分规模 % '+str(ns)+'|','|---|---|---|---|']
        for a,ref in pairs:
            q=compare(z[a],z[ref],len(ns))
            q['sizes']={str(n):compare(z[a][N==n],z[ref][N==n],1) for n in ns}
            results[a+' vs '+ref]=q
            lines.append(f"|{a} vs {ref}|{q['avg']:.4f}|[{q['low']:.4f}, {q['high']:.4f}]|"+', '.join(f"{v['avg']:.4f}" for v in q['sizes'].values())+'|')
        for a in metrics:
            if a.startswith('C8'):lines+=['',a+' 全员出解率 '+', '.join(f'{n} 城市 {v:.2%}' for n,v in metrics[a].items())]
        save(out/f'{t}_summary.json',dict(results=results,complete=metrics))
        if t=='C':
            ok=all(v['passed'] for v in list(results.values())[:2]);lines+=['','自适应双参照门槛'+('通过' if ok else '未通过')+'。']
        (out/'8C实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    b.status('completed',completed=total,total=3276,adaptive_passed=ok)
if __name__=='__main__':
    try:mainrun()
    except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
