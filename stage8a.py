import sys,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage7b_verified as b
from stage7b_verified import g,np,read,save,table,digest,fixed,contrast,gain
src=b.out
out=src.parent.parent/'20261217_阶段8A冻结候选独立复验'
out.mkdir(exist_ok=True);b.out=out
def main():
    b.check()
    noms=read(src/'E_freeze.json')['nominations']
    names={'quality_only0':'s0_quality_only_2_0','pareto0':'s0_pareto_0_1','meoh1':'s1_meoh_2_0'}
    assert all(noms[k]['name']==n for k,n in names.items())
    arms={'C8':None,**{k:noms[k]['rule'] for k in names}}
    maps={f'A{i:02}_{n}_{t}':g.generate(n,t,1071000000+i*1000+n+q) for i in range(6) for n in (200,400,600) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==126
    for tag in 'BDE':assert not set(hashes.values()).intersection(read(src/f'maps_{tag}.json').values())
    for p in out.parent.glob('20261216_阶段6*/protocol.json'):
        assert not set(hashes.values()).intersection(read(p).get('hashes',{}).values())
    files=[Path(__file__),Path(b.__file__),Path(b.c.__file__),Path(b.r.__file__),src/'E_freeze.json',b.ref/'policy.json']
    fixed(out/'plan.json',dict(names=names,arms=arms,hashes=hashes,files={str(p):digest(p) for p in files},api=0,design='126 fresh maps x 3 paired solver seeds x 4 arms. 1250ms incl routing. Primary meoh1 vs C8 and quality_only0, require each mean >=0.10%, stratified 95% lower >0 and all seed means positive; all trials complete >=95%. Pareto secondary. Frozen candidates only, not algorithm-level replication.'))
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
    x=g.generate(200,'uniform',1079999999)
    for rule in arms.values():b.solve(x,72101,rule)
    z={a:np.empty((126,3)) for a in arms};rows=[['map','seed','arm','length','elapsed','winner','complete','warnings']]
    for i,(key,x) in enumerate(maps.items()):
        order=list(arms);random.Random(817+i).shuffle(order)
        for j in range(3):
            s=2010000000+(3*i+j)*30000
            for a in order[j:]+order[:j]:
                v=b.unit('raw',key,x,s,a,arms[a]);z[a][i,j]=v['length']
                b.r.verify(v,x,s,a)
                rows.append([key,s,a,v['length'],v['elapsed'],v['winner'],int(all(t['length'] is not None for t in v['trials'])),len(v['warnings'])])
            b.status('running',completed=len(rows)-1,total=1512,map=key)
        print(time.strftime('%T'),i+1,key,flush=True)
    table(out/'per_seed.csv',rows)
    metrics={};results={}
    for a in arms:
        data=[v for v in rows[1:] if v[2]==a]
        metrics[a]=dict(complete=np.mean([v[6] for v in data]),selected=sum(v[5]==4 for v in data),ms=1000*np.mean([v[4] for v in data]),warnings=sum(v[7] for v in data))
    lines=['# 8A 冻结候选独立复验','','每图先平均三个种子的长度，按规模与分布分层重采样一万次。正值表示左组路线更短。','','|左组|对照|平均缩短 %|95% 区间 %|三个种子 %|200 / 400 / 600 %|','|---|---|---|---|---|---|']
    fmt=lambda x:', '.join(f'{q:.4f}' for q in x)
    for a,r in [('meoh1','C8'),('meoh1','quality_only0'),('meoh1','pareto0'),('quality_only0','C8'),('pareto0','C8')]:
        m=contrast(z[a],z[r]);d=gain(z[a].mean(1),z[r].mean(1))
        m.update(without_top5=np.sort(d)[:-5].mean(),wins=int(sum(d>0)),losses=int(sum(d<0)),by_distribution=dict(zip(g.labels,d.reshape(-1,7).mean(0))))
        results[a+' vs '+r]=m
        lines.append(f"|{a}|{r}|{m['avg']:.4f}|[{m['low']:.4f}, {m['high']:.4f}]|{fmt(m['seeds'])}|{fmt(m['sizes'])}|")
    ok=bool(min(m['complete'] for m in metrics.values())>=.95 and all(m['positive'] and m['avg']>=.1 for m in list(results.values())[:2]))
    lines+=['','双参照门槛'+('通过' if ok else '未通过')+'。只验证指定候选，不推断搜索方法整体优劣。']+[f"- {a} 平均返回 {v['ms']:.2f} ms，全员出解 {v['complete']:.2%}，新增角色获选 {v['selected']} 次。" for a,v in metrics.items()]
    save(out/'summary.json',dict(metrics=metrics,results=results,passed=ok))
    (out/'8A实验报告.md').write_text('\n'.join(lines),encoding='utf8');b.status('completed',completed=1512,passed=ok)
if __name__=='__main__':
    try:main()
    except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
