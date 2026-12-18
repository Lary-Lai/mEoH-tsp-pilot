from pathlib import Path
import numpy as np,csv,json
root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
src=root/'20261217_阶段8C跨规模与自适应路由'
out=root/'20261217_阶段8D-A理想路由诊断'
out.mkdir(exist_ok=True)
h=json.loads((src/'plan.json').read_text('utf8'))['hashes']
assert len(set(h.values()))==294
lines=['# 8D-A 同图互补诊断','','复用 8C 实测路线长度。正数表示比固定 M 缩短的百分比。每图先平均三个种子的路线长度，再等权平均各图的相对收益。A 和 C 分开报告，B 只探索 split3。','',
'逐次事后选择可看到每次最终成绩。逐图事后选择按三次均值选一个方案。两者均有事后偏差。留一验证每次仅用同图另两次的平均长度选方案，在留出的种子上计分。相对差不超过 1e-10 视作平局，平局用 M。未计入获取另两次成绩的成本。区间按规模和分布分层、以地图为单位重采样一万次，仅描述已有样本。','']
rows=[]
for t,a in [('A','C8M'),('C','C8M'),('B','split3')]:
 d={}
 for r in csv.DictReader((src/(t+'.csv')).open(encoding='utf-8-sig')):
    if r['arm'] not in ['M',a]:continue
    pair=d.setdefault(r['map'],{}).setdefault(int(r['seed']),{})
    assert r['arm'] not in pair
    pair[r['arm']]=float(r['length'])
 keys=sorted(d)
 assert set(keys)=={k for k in h if k.startswith(t)} and all(len(x)==3 for x in d.values())
 m,x=np.array([[[d[k][s][arm] for s in sorted(d[k])] for k in keys] for arm in ['M',a]])
 assert np.isfinite(m+x).all() and (np.minimum(m,x)>0).all()
 n=np.array([int(k.split('_')[1]) for k in keys])
 def gain(y):return 100*(1-y.mean(1)/m.mean(1))
 win=x<m*(1-1e-10);lose=m<x*(1-1e-10)
 use=(x.sum(1)[:,None]-x)<(m.sum(1)[:,None]-m)*(1-1e-10)
 y=np.where(use,x,m)
 v=np.array([gain(x),gain(np.minimum(m,x)),gain(np.where((gain(x)>1e-8)[:,None],x,m)),gain(y),100*(1-y.mean(1)/x.mean(1))]).T
 lines+=['## '+t+' 组 M 与 '+a,'','|规模|固定对手 %|逐次事后 %|逐图事后 %|留一对 M %|留一对另一方案 %|对手三胜|M 三胜|','|---|---|---|---|---|---|---|---|']
 for size in [0,*sorted(set(n))]:
    j=(n==size) if size else n>0
    lines.append('|'+str(size or '全部')+'|'+'|'.join(f'{z:.4f}' for z in v[j].mean(0))+f'|{win[j].all(1).sum()}|{lose[j].all(1).sum()}|')
 groups=np.array([[i for i,k in enumerate(keys) if k.split('_',1)[1]==g] for g in sorted({k.split('_',1)[1] for k in keys})])
 ix=np.random.default_rng(817).integers(groups.shape[1],size=(10000,*groups.shape))
 boot=v[groups[np.arange(len(groups))[:,None],ix],3].mean((1,2))
 lines+=['', '留一对 M 的 95%% 区间 [%.4f%%, %.4f%%]。'%tuple(np.percentile(boot,[2.5,97.5])),f'共 {len(keys)} 图，逐图均值对手胜 {(v[:,0]>1e-8).sum()} 图。留一选对手 {use.sum()}/{use.size} 次，实际胜 {(use&win).sum()} 次，负 {(use&lose).sum()} 次。各留出位置收益 % 为 '+', '.join(f'{z:.4f}' for z in (100*(1-y/m)).mean(0)),'']
 for i,k in enumerate(keys):rows.append([k,a,*v[i],win[i].sum(),lose[i].sum(),use[i].sum()])
with (out/'maps.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow('map other other_vs_M oracle_seed oracle_map held_vs_M held_vs_other wins losses switches'.split());w.writerows(rows)
(out/'诊断.md').write_text('\n'.join(lines),'utf8')
print('\n'.join(lines[5:]))

