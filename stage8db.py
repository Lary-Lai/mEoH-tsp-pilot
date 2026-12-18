from pathlib import Path
import numpy as np,csv,json,time
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
src=root/'20261217_阶段8C跨规模与自适应路由'
out=root/'20261217_阶段8D-B地图特征预测'
out.mkdir(exist_ok=True)
z=np.load(src/'cases.npz')
def feat(p):
 n=len(p);q=p-p.mean(0);r=np.linalg.norm(q,axis=1)
 d=cKDTree(p).query(p,k=6)[0][:,[1,5]]*np.sqrt(n)
 ev=np.linalg.eigvalsh(q.T@q)
 return np.array([np.log(n),ev[0]/ev[1],r.mean(),r.std()/r.mean(),*d.mean(0),*d.std(0),*(np.histogram2d(*p.T,bins=b,range=[[0,1],[0,1]])[0].std()*b*b/n for b in [4,8])])
def read(t):
 keys=[k for k in z.files if k.startswith(t)]
 d={}
 for row in csv.DictReader((src/(t+'.csv')).open(encoding='utf-8-sig')):
  if row['arm'] in ['M','C8M']:
   k=(row['map'],int(row['seed']),row['arm']);assert k not in d;d[k]=float(row['length'])
 assert len(keys)==126 and len(d)==756
 m,c=np.array([[[d[k,s,a] for s in sorted({l[1] for l in d if l[0]==k})] for k in keys] for a in ['M','C8M']])
 assert m.shape==(126,3) and np.all(m*c>0)
 return keys,[z[k] for k in keys],m,c
def gain(x,y):return 100*(1-x.mean(1)/y.mean(1))
def kernel(x,w,b):
 if b==0:return x@w.T/x.shape[1]
 return np.exp(-((x[:,None]-w)**2).mean(2)/(2*b*b))
def fit(x,y,b,l):
 mu=x.mean(0);sd=x.std(0);w=(x-mu)/sd
 coef=np.linalg.solve(kernel(w,w,b)+l*np.eye(len(w)),y-y.mean())
 return mu,sd,w,coef,y.mean()
def predict(x,model,b):
 mu,sd,w,coef,base=model
 return kernel((x-mu)/sd,w,b)@coef+base
ka,p,m,c=read('A');x=np.stack(list(map(feat,p)));y=gain(c,m)
fold=np.array([int(k[1:3]) for k in ka])
scores=[]
for b in [0,.5,1,2]:
 for l in [.1,1,10]:
  pred=np.zeros(len(y))
  for j in range(3):
   ii=fold!=j;pred[~ii]=predict(x[~ii],fit(x[ii],y[ii],b,l),b)
  scores.append((float(np.mean(np.where(pred>0,y,0))),b,l))
best,b,l=max(scores); model=fit(x,y,b,l)
(out/'freeze.json').write_text(json.dumps(dict(scores=scores,bandwidth=b,ridge=l,threshold=0,train=ka,model=[np.asarray(v).tolist() for v in model]),indent=1))
keys,p,m,c=read('C')
def route(q):return predict(feat(q)[None],model,b)[0]
pred=np.array(list(map(route,p)));assert np.isfinite(pred).all()
rng=np.random.default_rng(8172);ms=np.zeros((11,126))
for rep in range(11):
 for i in rng.permutation(126):
  start=time.perf_counter_ns();v=route(p[i]);ms[rep,i]=(time.perf_counter_ns()-start)/1e6
  assert abs(v-pred[i])<1e-8
policy=json.loads((src/'frozen_policy.json').read_text())
n=np.array(list(map(len,p)));sw=pred>0
r=np.where(sw[:,None],c,m);size=np.where(np.array([policy[str(i)]=='C8M' for i in n])[:,None],c,m)
delta=gain(c,m);g=gain(r,m)
groups=np.array([[i for i,k in enumerate(keys) if k[4:]==suffix] for suffix in sorted(set(k[4:] for k in keys))])
assert groups.shape==(42,3)
ix=groups[np.arange(42)[:,None],rng.integers(3,size=(10000,42,3))]
lines=['# 8D-B 地图特征回测','','A 组 126 图按重复批次三折，12 组线性或高斯核岭回归参数按验证路线缩短比例选择。输入为城市数对数、坐标主轴方差比、半径均值和变异系数、第一和第五近邻距离的尺度校正均值与标准差、两种网格密度离散度。预测 C8M 相对 M 的路线缩短百分比大于零才切换。','',f'入选核带宽 {b}（0 表示线性），正则系数 {l}，A 组筛选成绩 {best:.4f}%。C 组曾在此前分析中查看，未参与拟合。区间按规模和分布分层，按图重采样一万次。','']
for name,ref in [('M',m),('C8M',c),('规模规则',size)]:
 a=gain(r,ref);lo,hi=np.percentile(a[ix].mean((1,2)),[2.5,97.5]);s=(100*(1-r/ref)).mean(0)
 lines.append(f'- 对 {name} 缩短 {a.mean():.4f}%，95% 区间 [{lo:.4f}%, {hi:.4f}%]，三个种子位置 '+', '.join(f'{w:.4f}%' for w in s))
lines+=['', '|城市数|切换数/图数|切换后胜/负/平|相对 M 缩短 %|按规模规则对 M %|逐图事后 %|决策中位 ms|','|---|---|---|---|---|---|---|']
for a in [0,*sorted(set(n))]:
 j=n==a if a else n>0;d=delta[j&sw]
 lines.append(f'|{a or "全部"}|{len(d)}/{j.sum()}|{sum(d>1e-8)}/{sum(d< -1e-8)}/{sum(abs(d)<=1e-8)}|{g[j].mean():.4f}|{gain(size,m)[j].mean():.4f}|{np.maximum(delta[j],0).mean():.4f}|{np.median(ms[:,j]):.3f}|')
lines+=['',f'坐标已在内存，预热后每图计时 11 次。特征与决策 P95 为 {np.percentile(ms,95):.3f} ms。沿用原 1.25 秒求解记录，未扣除决策时间，未验证端到端收益。']
with (out/'predictions.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('map prediction_pct actual_C8M_vs_M_pct switch gain_pct median_ms'.split());w.writerows(zip(keys,pred,delta,sw,g,np.median(ms,0)))
(out/'报告.md').write_text('\n'.join(lines),'utf8');print('\n'.join(lines[4:]))
