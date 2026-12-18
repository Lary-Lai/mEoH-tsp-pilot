import sys,random,csv,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8c import b,g,np,read,save,fixed,digest,src,m,out as old
out=old.parent/'20261217_阶段8D-C0互补提名复验'
out.mkdir(exist_ok=True);b.out=out
def run():
 b.check()
 names=[r['name'] for r in csv.DictReader((src/'D_scores.csv').open(encoding='utf-8-sig'))]
 data={};cfg={}
 for name in names:
  rows=[read(f) for f in sorted((src/'D').glob('*_'+name+'_solo.json'))]
  assert len(rows)==42
  ids=[(r['map'],r['seed']) for r in rows]
  if not data:ref=ids
  assert ref==ids and all(r['config']==rows[0]['config'] for r in rows)
  cfg[name]=rows[0]['config'];data[name]=np.array([r['length'] for r in rows])
 base=data['s1_meoh_2_0'];assert cfg['s1_meoh_2_0']==m
 seen=[m];scores={}
 for k,v in data.items():
  if cfg[k] in seen:continue
  seen.append(cfg[k]);d=100*(1-v/base)
  scores[k]=(float(d.mean()),float(d.clip(0).mean()),float(d.min()))
 with (out/'screen.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['name','Q','positive_gain','worst']);w.writerows([[k,*v] for k,v in scores.items()])
 q=max(scores,key=lambda k:scores[k][0])
 pool=[k for k,v in scores.items() if v[0]>=-.5 and v[2]>=-3]
 h=max(pool,key=lambda k:scores[k][1])
 arms={'M':m,'Q':cfg[q]}
 if q!=h:arms['H']=cfg[h]
 print(len(scores),len(pool),q,scores[q],h,scores[h],flush=True)
 maps={f'J{i}_{n}_{label}':g.generate(n,label,1441000000+10000*i+j*100+a) for i in range(2) for j,n in enumerate([200,400,600]) for a,label in enumerate(g.labels)}
 fp={k:g.p.base.fingerprint(x) for k,x in maps.items()}
 assert len(set(fp.values()))==42
 for hashes in [read(old/'plan.json')['hashes'],*[read(src/f'maps_{s}.json') for s in 'BDE'],*[read(p).get('hashes',{}) for p in old.parent.glob('*阶段8[AB]*/plan.json')]]:
  assert not set(fp.values())&set(hashes.values())
 fixed(out/'plan.json',dict(script=digest(Path(__file__)),hashes=fp,arms=arms,Q=q,H=h,unique=len(scores),eligible=len(pool),api=0,gate='H held-out gain over M >=0.10%, lower CI >0, all seeds positive, exceeds Q held-out gain, mean solo >=-0.50%, no map mean below -3%. Same nomination inconclusive.'))
 if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
 z={k:np.zeros((42,3)) for k in arms};total=126*len(arms);done=0
 for i,(k,x) in enumerate(maps.items()):
  order=list(arms);random.Random(740+i).shuffle(order)
  for j in range(3):
   s=1450000000+(3*i+j)*30000
   for a in order[j:]+order[:j]:
    z[a][i,j]=b.unit('test',k,x,s,a,None,arms[a])['length']
    done+=1;b.status('C0',completed=done,total=total,map=k)
  print(i+1,k,flush=True)
 rng=np.random.default_rng(817);ix=rng.integers(2,size=(10000,2,21))*21+np.arange(21)
 def ci(v):return np.percentile(v[ix].mean((1,2)),[2.5,97.5])
 lines=['# 8D-C0 互补提名复验','',f'历史 81 条提案，去除 M 和重复配置后 {len(scores)} 种，{len(pool)} 种通过平均落后不超过 0.5%、单图不超过 3% 的初筛。质量提名 {q}，互补提名 {h}。','新图按规模和分布分层重采样一万次。用另两次配对均值决定是否换掉 M，评估留出种子，不计已知成绩的成本。仅用于诊断。']
 held={};ok=False
 for a in list(arms)[1:]:
  x=z[a];y=z['M'];delta=y-x
  pick=delta.sum(1)[:,None]-delta>1e-10
  solo=100*(1-x.mean(1)/y.mean(1));v=held[a]=100*(1-np.where(pick,x,y).mean(1)/y.mean(1))
  seeds=(100*np.where(pick,delta/y,0)).mean(0)
  lines+=['',f'{a} 单独收益 {solo.mean():.4f}%，最差图 {solo.min():.4f}%，逐图事后收益 {solo.clip(0).mean():.4f}%，留一收益 {v.mean():.4f}%，95% 区间 {ci(v).round(4)}%，三个位置 {seeds.round(4)}%。']
  if a=='H':
   diff=v-held['Q'];lines+=[f'H 相对 Q 的留一收益差 {diff.mean():.4f} 个百分点，区间 {ci(diff).round(4)}。']
   ok=bool(v.mean()>=.1 and ci(v)[0]>0 and seeds.min()>0 and diff.mean()>0 and solo.mean()>=-.5 and solo.min()>=-3)
 lines+=['通过初筛，可做小规模进化。' if ok else '未通过或提名相同，不能据此判定互补提名有效。']
 (out/'报告.md').write_text('\n'.join(lines),'utf8');b.status('completed',completed=done,total=total,passed=ok)
if __name__=='__main__':
 try:run()
 except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
