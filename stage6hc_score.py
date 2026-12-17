import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6hc_pre import *
ar=np.load(out/'replay.npz');grid=ar['grid'].tolist();z=ar['z'];ref=ar['ref']
assert keys==list(ar['keys']) and all(k.startswith('A') for k in keys[:84]) and all(k.startswith('B') for k in keys[84:])
def at(t):return z[:,:,:,grid.index(t)]
end=at(1250);base=end[:,:,0]
def delta(x,y):return gain(x.mean(1),y.mean(1))
def take(x,a):return np.take_along_axis(x,a[:,:,None],2)[:,:,0]
def race(pool,t,d=0):
    x=at(t)[:,:,pool];a=np.array(pool)[x.argmin(2)]
    full=np.isfinite(x).all(2);none=~np.isfinite(x).any(2)
    assert np.all(a[none]==0)
    gross=take(end,a);net=take(at(1250-(len(pool)-1)*t-d),a)
    assert np.isfinite(net).all() and np.all(net>=gross)
    return a,full,none,gross,net
def score(pool,t,s):
    a,full,none,gross,net=race(pool,t)
    return [''.join(map(str,pool)),t,(len(pool)-1)*t,full[s].mean()*100,none[s].mean()*100,(gross[s]==end[s][:,:,pool].min(2)).mean()*100,delta(gross,base)[s].mean(),delta(net,base)[s].mean(),delta(net,ref)[s].mean()]
header=['roles','ms_each','lost_ms','complete_pct','none_pct','best_hit_pct','gross_pct','net_pct','vs_addQ_pct']
A=slice(0,84);B=slice(84,None)
dev=[score(p,t,A) for p in pools for t in times]
table(out/'C2_development.csv',[header]+dev)
r=max((v for v in dev if v[3]>=95),key=lambda v:v[7])
fixed(out/'nomination.json',dict(pool=r[0],ms=r[1],source=digest(out/'replay.npz'),script=digest(Path(__file__))))
p=tuple(map(int,r[0]));t=r[1];test=score(p,t,B);print('A',r,'B',test)
a,full,none,gross,net=race(p,t)
def stat(x,y):
    d=delta(x,y)[B];s=gain(x[B],y[B]).mean(0)
    ix=np.random.default_rng(618).integers(6,size=(10000,6,21))
    lo,hi=np.percentile(d.reshape(6,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
    return dict(avg=d.mean(),lo=lo,hi=hi,seeds=s.tolist(),scales=d.reshape(6,3,7).mean((0,2)).tolist(),passed=bool(lo>0 and min(s)>0 and d.mean()>=.1))
stats={k:stat(x,y) for k,x,y in [('gross',gross,base),('net',net,base),('vs_addQ',net,ref),('cost',net,gross)]}
ok=bool(test[3]>=95 and stats['net']['passed'] and stats['vs_addQ']['passed'])
print(stats,ok)
other=[score(q,u,B) for q in pools for u in times]
table(out/'C3_diagnostic.csv',[header]+other)
rows=[['key','seed_index','winner','complete','none','fixed','addQ','gross','net']]+[[k,j,roles[a[i,j]],full[i,j],none[i,j],base[i,j],ref[i,j],gross[i,j],net[i,j]] for i,k in enumerate(keys) for j in range(3)]
table(out/'frozen_per_seed.csv',rows)
hit=[v for v in other if v[0]=='0123']
table(out/'C1_four.csv',[header]+hit)
print('four',hit,'best diagnostic',max(other,key=lambda x:x[7]))
extra={str(d):delta(race(p,t,d)[4],base)[B].mean() for d in (0,1,5,10)}
print(extra)
save(out/'summary.json',dict(stats=stats,extra_ms=extra,passed=ok,development=dict(zip(header,r)),test=dict(zip(header,test))))
lines=['# 6H-C 预试跑选优实验','','每个算法各试跑一次，取当时最短路线对应的算法继续，之后不再切换。只比较同图同种子。单次总预算 1250 毫秒。无结果者不参与比较，全部无结果则回到 R0。历史轨迹假定可以无损暂停续算，未实测调度开销。','']+[f'- R{i} 为 {v}' for i,v in enumerate(roles)]+['','## C1 四候选早期表现（126 张历史验证图）','','|每个试跑 ms|全部有解 %|命中最终最优 %|不扣时收益 %|扣时后收益 %|','|---|---|---|---|---|']+[f'|{v[1]}|{v[3]:.2f}|{v[5]:.2f}|{v[6]:.4f}|{v[7]:.4f}|' for v in hit]+['','## C2 组合选择','', '开发集 84 张图。固定保留 R0，比较 7 种组合和 5 档时间。仅考虑完成率至少 95% 的组合，以扣时后相对 R0 的收益排序。', '',f'锁定角色 {r[0]}，每个 {t} ms，落选者占用 {r[2]} ms。开发改善 {r[7]:.4f}%。','','## C3 锁定后回放','',f'验证集 126 张图，每图 3 个配对种子。全部有解比例 {test[3]:.2f}%。先在图内平均再算逐图缩短比例。按规模与分布分层重采样一万次。正值为路线缩短。','','|比较|改善 %|95% 区间 %|','|---|---|---|']+[f"|{name}|{stats[k]['avg']:.4f}|[{stats[k]['lo']:.4f}, {stats[k]['hi']:.4f}]|" for k,name in [('gross','不扣时对 R0'),('net','扣时对 R0'),('vs_addQ','扣时对原三角色路由'),('cost','扣时对不扣时')]]+['','进入真实计时的条件为全部有解比例至少 95%，相对两组参照均改善至少 0.10%，区间下界大于零且三个种子均为正。结论为'+('通过' if ok else '未通过')+'。其他组合仅供诊断。数据沿用 6G，不能替代新地图真实计时。']
(out/'6HC预试跑实验报告.md').write_text('\n'.join(lines),encoding='utf8')
