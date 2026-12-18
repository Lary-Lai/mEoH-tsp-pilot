import sys,random,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import stage8dc_auto as p
from stage8dc_auto import b,np,save,read,fixed,digest,arms
out=p.out.parent/'20261218_阶段8D-C1至D'
p.out=b.out=out;p.api=out/'api'
def confirm():
 nom=read(out/'C2_nominations.json')
 fixed(out/'freeze.json',nom)
 rules={'T':arms['Q'],**{k:v['rule'] for k,v in nom.items() if v}}
 data=p.maps('D',2,1741000000)
 fp=set(read(out/'mapsD.json').values())
 for file in out.parent.glob('*阶段8D-C0P*/maps*.json'):assert fp.isdisjoint(read(file).values())
 folder=out/'D';folder.mkdir(exist_ok=True)
 z={a:np.zeros((42,3)) for a in [*arms,*rules]};valid={a:0 for a in rules}
 b.h.cfg[b.roles[0]]=arms['M'];done=0
 for i,(k,x) in enumerate(data.items()):
  for j in range(3):
   s=1750000000+(3*i+j)*30000
   order=list(z);random.Random(s).shuffle(order)
   for a in order:
    b.check();file=folder/f'{k}_{s}_{a}.json'
    if a in arms:v=b.unit('D',k,x,s,a,None,arms[a])
    else:
     if file.exists():v=read(file)
     else:
      b.h.cfg[b.roles[1]]=rules[a]
      v=p.choose(x,s,'T',None);v.update(map=k,arm=a,config=rules[a]);b.check();save(file,v)
     assert v['config']==rules[a]
     valid[a]+=int(all(q['length'] is not None for q in v['trials']))
    y=x[v['route']];assert sorted(v['route'])==list(range(len(x))) and abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
    z[a][i,j]=v['length'];done+=1;b.status('D',completed=done,total=len(z)*126)
 ix=np.random.default_rng(817).integers(2,size=(10000,2,21))*21+np.arange(21)
 report={}
 for a in rules:
  ok=valid[a]>=120;row={'complete':valid[a]/126}
  for r in ['M','Q','T']:
   v=100*(1-z[a].mean(1)/z[r].mean(1));ci=np.percentile(v[ix].mean((1,2)),[2.5,97.5]);seeds=100*(1-z[a]/z[r]).mean(0)
   row[r]=dict(mean=v.mean(),ci=ci.tolist(),seeds=seeds.tolist())
   ok=ok and v.mean()>=.1 and ci[0]>0 and seeds.min()>0
  row['screen']=bool(ok);report[a]=row
 save(out/'D_summary.json',report);b.status('completed',completed=done,total=done)
def run():
 b.check()
 fixed(out/'protocol.json',dict(files={f:digest(Path(__file__).with_name(f)) for f in ['stage8dc_run.py','stage8dc_auto.py','stage7night_verified.py']},arms=arms,api_max=60,design='Exploratory despite P2 miss. C1 6 Pareto calls. C2 3 runs x 3 groups x 6. Advance if any survivor Q>=-0.5 worst>=-3 and held C>=0.10%. D all eligible nominations frozen vs M,Q,T on 42 new maps x3. 150ms per arm, 1250ms total. Exploratory per nominee >=0.10% vs all, positive CI lower and seeds, >=95% complete.'))
 for t in ['C1','C2']:
  b.status(t+'_setup')
  if not p.evolve(t):b.status('stop_'+t+'_gate');return
 os.environ.pop('DEEPSEEK_API_KEY',None);confirm()
if __name__=='__main__':
 try:run()
 except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
