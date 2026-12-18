import sys,time,os,random,json,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
session_key=os.environ.pop('DEEPSEEK_API_KEY','')
from stage8dc0r import b,g,np,read,save,fixed,digest,src,old,prev,out as R,arms
from scipy.spatial import cKDTree
out=R.parent/'20261217_阶段8D-C0P及进化'
out.mkdir(exist_ok=True);b.out=out
def load_functions(file,names,ns):
 tree=ast.parse(Path(__file__).with_name(file).read_text('utf-8-sig'))
 tree.body=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in names]
 exec(compile(tree,file,'exec'),ns)
load_functions('stage8db.py',['feat','kernel','fit','predict'],globals())
def train():
 z=np.load(prev/'cases.npz');xs=[];ys=[]
 for k in z.files:
  xs.append(feat(z[k]))
  a,c=[np.mean([read(p)['length'] for p in (prev/'test').glob(k+'_*_'+tag+'.json')]) for tag in 'MQ']
  ys.append(100*(1-c/a))
 assert len(xs)==42 and np.isfinite(ys).all()
 return fit(np.array(xs),np.array(ys),2,.1)
def maps(t,count,base):
 data={f'{t}{i}_{n}_{label}':g.generate(n,label,base+10000*i+j*100+a) for i in range(count) for j,n in enumerate([200,400,600]) for a,label in enumerate(g.labels)}
 fp={k:g.p.base.fingerprint(x) for k,x in data.items()}
 assert len(set(fp.values()))==len(data)
 for p in [old/'plan.json',prev/'plan.json',R/'plan.json',*out.glob('maps*.json')]:
  if p.name=='maps'+t+'.json':continue
  v=read(p);assert not set(fp.values())&set(v.get('hashes',v).values())
 fixed(out/('maps'+t+'.json'),fp)
 if not (out/(t+'.npz')).exists():np.savez(out/(t+'.npz'),**data)
 return data
def choose(x,s,a,model):
 if a=='F':
  start=time.perf_counter();w='Q' if predict(feat(x)[None],model,2)[0]>0 else 'M'
  budget=1.25-(time.perf_counter()-start)
  v=b.h.solve(b.roles['MQ'.index(w)],x,s,budget)
  v.update(winner=w,elapsed=time.perf_counter()-start,decision=1.25-budget)
  assert v['events'][-1][0]<=budget
 else:
  v=b.c.trial(x,s,'final',{str(len(x)):['01',150,True]})
  assert v['events'][-1][0]<=1.25
 return v
def phasep():
 model=train()
 for i,a in enumerate('MQ'):b.h.cfg[b.roles[i]]=arms[a]
 data=maps('P',2,1611000000);folder=out/'P';folder.mkdir(exist_ok=True)
 z={a:np.zeros((42,3)) for a in 'MQFT'};done=valid=0
 for i,(k,x) in enumerate(data.items()):
  for j in range(3):
   s=1620000000+(3*i+j)*30000
   order=list(z);random.Random(s).shuffle(order)
   for a in order:
    b.check();f=folder/f'{k}_{s}_{a}.json'
    if a in arms:v=b.unit('P',k,x,s,a,None,arms[a])
    elif f.exists():v=read(f)
    else:
     v=choose(x,s,a,model);v.update(seed=s,map=k,arm=a);b.check();save(f,v)
    y=x[v['route']];assert sorted(v['route'])==list(range(len(x))) and abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
    if a=='T':valid+=int(all(r['length'] is not None for r in v['trials']))
    z[a][i,j]=v['length'];done+=1;b.status('P',completed=done,total=504)
 ix=np.random.default_rng(817).integers(2,size=(10000,2,21))*21+np.arange(21)
 report={'complete':valid/126};passed=[]
 for a in 'FT':
  ok=a=='F' or valid>=120
  for t in 'MQ':
   v=100*(1-z[a].mean(1)/z[t].mean(1));seeds=100*(1-z[a]/z[t]).mean(0)
   ci=np.percentile(v[ix].mean((1,2)),[2.5,97.5])
   report[a+' vs '+t]=dict(mean=v.mean(),ci=ci.tolist(),seeds=seeds.tolist())
   ok=ok and v.mean()>=.1 and ci[0]>0 and seeds.min()>0
  if ok:passed.append(a)
 report['passed']=passed;save(out/'P_summary.json',report);return passed
import http.client
h=b.h;bank=b.bank;roles=b.roles;check=b.check;api=out/'api'
def prompt(menu,parents,history,group):
 goal='maximize Q' if group=='quality_only' else 'seek diverse children maximizing both Q and C. C is percent route saving vs M when another paired solver seed indicates the child beats M, otherwise M is retained. Favor repeatable gains on subsets and Q >= -0.5.'
 return 'Choose one TSP heuristic. Return only JSON {"choice":integer}, zero based. Q is average percent shorter than fixed M in 1250ms. '+goal+' Base and alternate construct tours; alternate every period. width sets local improvement neighborhood. rank, power, mismatch tune density costs. '+json.dumps(dict(parents=parents,history=history,menu=menu))
load_functions('stage7night_verified.py',['proposal'],globals())
def evolve(t):
 api.mkdir(exist_ok=True)
 if session_key:os.environ['DEEPSEEK_API_KEY']=session_key
 if not os.getenv('DEEPSEEK_API_KEY'):raise RuntimeError('credential unavailable')
 pilot=t=='C1';data=maps(t,1,1651000000 if pilot else 1671000000)
 def measure(name,rule):
  return np.array([[b.unit(t,k,x,(1660000000 if pilot else 1680000000)+(2*i+j)*30000,name,None,rule)['length'] for j in range(2)] for i,(k,x) in enumerate(data.items())])
 ref=measure('M',arms['M'])
 groups=['pareto'] if pilot else ['quality_only','pareto','meoh']
 results={};nom={};scores={}
 for run in range(1 if pilot else 3):
  hist={a:[] for a in groups};parents={a:list(arms.values()) for a in groups}
  for gen in range(2):
   for step in range(3):
    for j in range(len(groups)):
     group=groups[(run+step+gen+j)%len(groups)]
     name=f'{t}_{run}_{group}_{gen}_{step}'
     b.check();rec=proposal(name,group,(800 if pilot else 900)+run*100+gen*10+step,parents[group],hist[group])
     rule=h.cfg[name]=rec['rule'];x=measure(name,rule);d=ref-x
     q=100*(1-x.mean(1)/ref.mean(1));c=100*(np.where(d[:,::-1]>1e-10,d,0).mean(1)/ref.mean(1))
     scores[name]=(float(q.mean()),float(c.mean()))
     results[name]=dict(name=name,rule=rule,Q=scores[name][0],C=scores[name][1],worst=float(q.min()),tokens=rec['usage'].get('total_tokens'))
     hist[group].append(results[name]);save(out/(t+'_scores.json'),results);b.status(t,completed=len(results),total=6 if pilot else 54)
   for group in groups:
    ids=[row['name'] for row in hist[group]]
    pool=sorted(ids,key=lambda i:-scores[i][0])[:3] if group=='quality_only' else h.select(ids,scores,group,3)
    parents[group]=[h.cfg[i] for i in pool]
    if gen==1:
     allowed=[i for i in pool if scores[i][0]>=-.5 and results[i]['worst']>=-3]
     pick=max(allowed,key=lambda i:scores[i][int(group!='quality_only')]) if allowed else None
     nom[f'{run}_{group}']=results.get(pick)
 save(out/(t+'_nominations.json'),nom)
 return any(v and v['C']>=.1 for v in nom.values())
def main():
 fixed(out/'protocol.json',dict(files={f:digest(Path(__file__).with_name(f)) for f in ['stage8dc_auto.py','stage8dc0r.py','stage8db.py','stage7night_verified.py']},arms=arms,design='R gate as frozen. P 42 fresh maps x 3 seeds, M Q feature F (trained on C0, fixed kernel) trial T (150ms each, continue winner), 1250ms inclusive. Either must beat both by >=0.10%, positive lower 95% bootstrap and 3 seed gains; T >=95% trials complete. Exploratory. C1 Pareto 6 calls; eligible survivor C>=0.10%, Q>=-0.5%, worst>=-3% to start C2. C2 3 matched runs x 3 arms x 2 generations x 3 calls. Each stage has separate 21 maps x2 seeds. C uses other seed decision. Search only, no independent claims.',api_max=60))
 while True:
  b.check();s=read(R/'state.json')
  if s['stage']=='completed':break
  if s['stage']!='R':raise InterruptedError('R stopped')
  if time.time()-(R/'state.json').stat().st_mtime>90:
   import subprocess
   if str(s['pid']) not in subprocess.check_output(['tasklist','/FI','PID eq '+str(s['pid']),'/NH']).__str__():
    subprocess.run([sys.executable,'-u','stage8dc0r.py'],check=True);continue
  b.status('waiting_R',completed=s['completed'],total=756);time.sleep(15)
 if not read(R/'summary.json')['passed']:return b.status('stop_R_gate')
 if not phasep():return b.status('stop_P_gate')
 if not evolve('C1'):return b.status('stop_C1_gate')
 evolve('C2');b.status('completed_search')
if __name__=='__main__':
 try:main()
 except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise

