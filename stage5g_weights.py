import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage5f_router import *
out=base/'20261215_阶段5G路由泛化'
out.mkdir(exist_ok=True)
def assess(x,w):
    w=np.array(w,dtype=float);w/=w.sum()
    draw=np.random.default_rng(51716).integers(len(x),size=(10000,len(x),len(w)))
    mu=w@x.mean(0)
    boot=(x[draw,np.arange(len(w))].mean(1)*w[None,:,None]).sum(1)
    gains=100*(1-mu[-1]/mu[:-1])
    intervals=np.percentile(100*(1-boot[:,[-1]]/boot[:,:-1]),[2.5,97.5],axis=0)
    return int(mu[:-1].argmin()),np.column_stack([gains,intervals.T])
if __name__=='__main__':
    p=read(dest/'protocol.json');arms=p['arms']
    z=np.empty((12,7,3,4))
    records=list(csv.DictReader((dest/'per_seed.csv').open(encoding='utf-8-sig')))
    lut={(r['map'],int(r['group']),r['arm']):r for r in records}
    assert len(records)==len(lut)==1008
    for i,j,g in np.ndindex(12,7,3):
        k=f'{i:02}_{labels[j]}';b=read(dest/f'{k}_{g}.json')
        for h,n in enumerate(arms):
            l=float(lut[k,g,n]['length'])
            assert abs(l-b['data'][n]['length'])<1e-8
            z[i,j,g,h]=l
    x=z.mean(2)
    scenarios={'equal':np.ones(7)}
    for j,t in enumerate(labels):scenarios['omit_'+t]=1-np.eye(7)[j]
    for q in [.05,.1,.2,.3,.5]:scenarios[f'uniform_{q}']=[q]+[(1-q)/6]*6
    rows=[['scenario','reference','best_fixed','gain_pct','low','high','all_positive']]
    lines=['# 5G-A 地图比例敏感性分析','','复用 5F 的 84 张地图。均匀图占比变化时，其余六类均分剩余权重。逐一去掉某类时，其余类别等权。每种情形重新比较全部固定算法。区间来自一万次按类型分层、按图配对重采样，未校正多重比较。','','|情形|最佳固定算法|相对该算法缩短|95% 区间|三组下界均为正|','|---|---|---:|---|---|']
    for key,w in scenarios.items():
        k,v=assess(x,w)
        if key=='equal':assert np.allclose(v,list(read(dest/'summary.json')['gains'].values()))
        ok=bool(np.all(v[:,1]>0))
        for i,r in enumerate(v):rows.append([key,arms[i],arms[k],*r,ok])
        lines.append(f'|{key}|{arms[k]}|{v[k,0]:.4f}%|[{v[k,1]:.4f}%, {v[k,2]:.4f}%]|'+('是' if ok else '否')+'|')
        print(key,arms[k],v[k].round(4),ok)
    table(out/'5G-A.csv',rows)
    (out/'5G-A.md').write_text('\n'.join(lines),encoding='utf8')

