import sys,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage7b_verified as b
from stage7b_verified import g,np,read,save,table,digest,fixed,contrast,gain
src=b.out
out=src.parent.parent/'20261217_阶段8B独立质量与互补消融'
out.mkdir(exist_ok=True);b.out=out
def main():
    b.check()
    v=read(src/'E_freeze.json')['nominations']['meoh1']
    assert v['name']=='s1_meoh_2_0'
    m=v['rule'];r0=b.h.cfg[b.roles[0]]
    mainarms={'R0':r0,'M':m,'C8':None,'C8M':m}
    variants={'M':m,'only_split3':dict(m,base='split3'),'only_double':dict(m,alternate='double_end'),'period4':dict(m,period=4),'rank32':dict(m,rank=32),'no_density':dict(m,power=0,mismatch=0),'one_pass':dict(m,passes=1),'no_repair':dict(m,repair=0)}
    maps={f'{tag}{i:02}_{n}_{t}':g.generate(n,t,1081000000+q+1000*i+n+100000*k) for k,(tag,count) in enumerate([('main',6),('ablation',2)]) for i in range(count) for n in [200,400,600] for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==168
    for p in [src/f'maps_{t}.json' for t in 'BDE']:assert not set(hashes.values()).intersection(read(p).values())
    for p in list(out.parent.glob('20261216_阶段6*/protocol.json'))+list(out.parent.glob('20261217_阶段8A*/plan.json')):
        assert not set(hashes.values()).intersection(read(p).get('hashes',{}).values())
    files=[Path(__file__),Path(b.__file__),Path(b.c.__file__),Path(b.r.__file__),Path(b.h.__file__),Path(g.__file__),src/'E_freeze.json',b.ref/'policy.json']
    fixed(out/'plan.json',dict(files={str(p):digest(p) for p in files},main=mainarms,ablation=variants,hashes=hashes,api=0,design='M=s1_meoh_2_0. 126 fresh maps x 3 paired seeds. Independent strength M vs R0; complementary gain C8M must beat both C8 and M, >=95% complete. Each comparison requires positive 95% lower bound and 3 positive solver seed means; additionally report practical threshold >=0.10%. C8M vs R0 and M vs C8 diagnostic. 42 other maps x 3 seeds, standalone ablations exploratory only. 1250ms incl routing, last iteration may delay return. No claims on search superiority.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    x=g.generate(200,'uniform',1089999999)
    for a,rule in mainarms.items():
        if a.startswith('C8'):b.solve(x,71991,rule)
        else:b.solve(x,71991,solo=rule)
    lines=['# 8B 独立求解与组合互补','','M 为 s1_meoh_2_0，C8M 为加入 M 的 C8。每图合并三种子，再平均路线缩短率。按规模和分布分层重采样一万次。正值表示左侧路线更短。每组限时 1250 ms，末轮超时结果不计。']
    total=0
    for tag,arms in [('main',mainarms),('ablation',variants)]:
        cases=[(k,x) for k,x in maps.items() if k.startswith(tag)]
        z={a:np.empty((len(cases),3)) for a in arms}
        rows=[['map','seed','arm','length','elapsed','winner','complete','warnings']]
        for i,(k,x) in enumerate(cases):
            order=list(arms);random.Random(881+i).shuffle(order)
            for j in range(3):
                s=(2110000000 if tag=='main' else 2130000000)+(i*3+j)*30000
                for a in order[j:]+order[:j]:
                    routed=a.startswith('C8')
                    rec=b.unit(tag,k,x,s,a,arms[a] if routed else None,None if routed else arms[a])
                    if routed:b.r.verify(rec,x,s,a)
                    z[a][i,j]=rec['length']
                    rows.append([k,s,a,rec['length'],rec['elapsed'],rec.get('winner',-1),int(all(q['length'] is not None for q in rec.get('trials',[]))),len(rec['warnings'])])
                    total+=1
                b.status(tag,completed=total,total=2520,phase_done=len(rows)-1,phase_total=len(cases)*len(arms)*3,map=k)
            print(time.strftime('%T'),tag,i+1,k,flush=True)
        table(out/(tag+'.csv'),rows)
        metrics={};results={}
        for a in arms:
            subset=[v for v in rows[1:] if v[2]==a]
            metrics[a]=dict(ms=1000*np.mean([v[4] for v in subset]),complete=np.mean([v[6] for v in subset]),warnings=sum(v[7] for v in subset),selected=sum(v[5]==4 for v in subset))
        pairs=[('M','R0'),('C8M','C8'),('C8M','M'),('M','C8'),('C8M','R0')] if tag=='main' else [('M',a) for a in arms if a!='M']
        lines+=['','## '+('126 张新图主检验' if tag=='main' else '42 张独立图的单算法消融，未校正多重比较，仅作探索'),'','|方案|参照|平均改善 %|95% 区间 %|三个种子 %|200 / 400 / 600 %|','|---|---|---|---|---|---|']
        fmt=lambda x:', '.join(f'{v:.4f}' for v in x)
        for a,t in pairs:
            q=contrast(z[a],z[t]);d=gain(z[a].mean(1),z[t].mean(1))
            q.update(practical=bool(q['positive'] and q['avg']>=.1),wins=int(sum(d>0)),losses=int(sum(d<0)),without_top5=np.sort(d)[:-5].mean(),distribution=dict(zip(g.labels,d.reshape(-1,7).mean(0))))
            results[a+' vs '+t]=q
            lines.append(f"|{a}|{t}|{q['avg']:.4f}|[{q['low']:.4f}, {q['high']:.4f}]|{fmt(q['seeds'])}|{fmt(q['sizes'])}|")
        if tag=='main':
            flags={k:dict(standalone=results['M vs R0'][k],complement=bool(min(metrics[a]['complete'] for a in ['C8','C8M'])>=.95 and results['C8M vs M'][k] and results['C8M vs C8'][k])) for k in ['positive','practical']}
            lines+=['','方向支持要求区间下界与三个种子均为正。实用门槛另要求平均缩短至少 0.10%。互补须同时超过原 C8 与单独运行的 M。',str(flags)]
        save(out/(tag+'_summary.json'),dict(results=results,metrics=metrics,main_flags=flags))
        (out/'8B实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    b.status('completed',completed=total,total=2520,flags=flags)
if __name__=='__main__':
    try:main()
    except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
