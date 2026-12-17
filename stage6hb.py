import sys,csv,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial.distance import cdist
root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
a=root/'20261216_阶段6HA细粒度特征预测'
g=root/'20261216_阶段6G角色互补上限与分工复验'
out=root/'20261216_阶段6HB保守切换'
out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,data):
    (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(n,ls):
    with (out/n).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(ls)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
T=[.2,.1,.05]
plan=dict(thresholds=T,protocol='Outer 10 blocks of 21 maps. Within each outer training set refit 9 inner folds. Maximize mean gross gain vs fixed on 189 OOF maps, ties prefer larger threshold. Always charge recorded fine cost in outer replay, including fallback. Screen nested vs fixed and addQ >=0.10%, lower CI>0 and all seeds positive. Compare with fine. No API.',inputs={p.name:sha(p) for p in [Path(__file__),a/'features.npz',a/'predictions.csv',g/'protocol.json']})
if (out/'plan.json').exists():assert read(out/'plan.json')==plan
else:save('plan.json',plan)
ar=np.load(a/'features.npz');X,Y,K,F=[ar[s] for s in ('X','Y','keys','fold')]
roles=read(g/'protocol.json')['roles']
fine={r['map']:r for r in rows(a/'predictions.csv') if r['method']=='fine'}
ref={r['map']:r for t in 'AB' for r in rows(g/(t+'_replay.csv')) if r['policy']=='addQ'}
assert len(fine)==len(ref)==len(set(K))==210 and np.all(np.bincount(F)==21)
def predict(train,test):
    x=X[train];y=Y[train];mu=x.mean(0);sd=x.std(0).clip(1e-7);u=y.mean(0);z=(x-mu)/sd
    kernel=lambda q:np.exp(-cdist(q,z,'sqeuclidean')/(2*x.shape[1]))
    return u+kernel((X[test]-mu)/sd)@np.linalg.solve(kernel(z)+np.eye(len(z)),y-u)
P=np.zeros_like(Y);cut=np.zeros(len(K));log=[['fold','chosen',*T]]
for j in range(10):
    tr=F!=j;P[~tr]=predict(tr,~tr)
    inner=np.zeros_like(Y)
    for i in range(10):
        if i!=j:inner[F==i]=predict(tr&(F!=i),F==i)
    s=inner[tr];ys=Y[tr];best=s.argmax(1)
    scores=[np.where(s.max(1)>=t,ys[np.arange(len(s)),best],0).mean() for t in T]
    threshold=T[np.argmax(scores)];cut[~tr]=threshold;log.append([j,threshold,*scores])
table('folds.csv',log)
assert np.allclose(P,[[float(fine[k]['pred'+str(i)]) for i in range(4)] for k in K],atol=1e-10,rtol=0)
print('Verified all outer predictions',cut[::21],flush=True)
def arr(d):return np.array([[float(d[k]['seed'+str(i)]) for i in range(3)] for k in K])
vals={'addQ':arr(ref),'fine':arr(fine)}
base=[];fallback=[]
for k in K:
    vs=[read(g/k[0]/f'{k}_{j}_0.json') for j in range(3)]
    assert all(v['key']==k and v['role']==roles[0] for v in vs)
    base.append([v['length'] for v in vs])
    fallback.append([min(l for t,l in v['events'] if t+float(fine[k]['ms'])/1000<=1.25) for v in vs])
vals['fixed']=np.array(base);sel=P.argmax(1)
assert all(roles[s]==fine[k]['role'] for k,s in zip(K,sel))
switches={'fine':sel!=0}
for n,t in [('0.05',.05),('0.10',.1),('0.20',.2),('nested',cut)]:
    sw=P.max(1)>=t;switches[n]=sw
    vals[n]=np.where(sw[:,None],vals['fine'],fallback)
idx=np.random.default_rng(61619).integers(10,size=(10000,10,21))
gain=lambda x,y:100*(1-x/y)
summary={};report=['# 6H-B 保守切换离线检验','','210 张历史图分为 10 折，每折包含 21 种规模和分布组合。外层每次保留 21 张图，内层在其余 189 张上做九折预测，按平均路线缩短比例选择门槛。预测收益达到门槛才切换。内层按不扣时的收益选择，外层沿用 6H-A 逐图预测耗时，即使回到固定算法也扣时。','','正数表示路线缩短。先对每图三个种子取平均再算改善。按规模和分布分层重采样一万次，区间未计入重新训练波动。fixed 为固定强算法，addQ 为原三角色路由，fine 为无门槛，nested 为内层选择。固定门槛只供诊断。','','|门槛（%）|对照|切换图数|切换胜/负|平均改善 %|95% 区间 %|','|---|---|---:|---|---:|---|']
for n,sw in switches.items():
    v=vals[n];delta=gain(v.mean(1),vals['fixed'].mean(1))
    st=dict(count=int(sum(sw)),wins=int(sum(delta[sw]>0)),loss=int(sum(delta[sw]<0)),gross=float(np.mean(np.where(sw,Y[np.arange(len(K)),sel],0))))
    for r in ['fixed','addQ','fine']:
        if n==r:continue
        d=gain(v.mean(1),vals[r].mean(1));seeds=gain(v,vals[r]).mean(0)
        lo,hi=np.percentile(d.reshape(10,21)[idx,np.arange(21)].mean((1,2)),[2.5,97.5])
        st[r]=dict(avg=d.mean(),low=lo,high=hi,seeds=seeds.tolist(),foldwins=int(sum(d.reshape(10,21).mean(1)>0)),passed=bool(d.mean()>=.1 and lo>0 and seeds.min()>0))
        if r=='fixed' or n=='nested':report.append(f"|{n}|{r}|{st['count']}|{st['wins']}/{st['loss']}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|")
    summary[n]=st
ok=all(summary['nested'][r]['passed'] for r in ['fixed','addQ'])
report+=['','外层各折所选门槛（%）为 '+', '.join(map(str,cut[::21]))+'。','',('通过' if ok else '未通过')+'离线筛选。要求相对两个参照均改善至少 0.10%，区间下界为正，且三个种子均为正。历史轨迹回放无法替代新图独立确认。']
save('results.json',summary)
table('decisions.csv',[['map','fold','threshold_pct','pred_pct','selected','gain_vs_fixed_pct']]+[[k,F[i],cut[i],P[i].max(),roles[sel[i] if switches['nested'][i] else 0],gain(vals['nested'][i].mean(),vals['fixed'][i].mean())] for i,k in enumerate(K)])
(out/'6H-B实验报告.md').write_text('\n'.join(report),encoding='utf8')
print(summary['nested'])
