import sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage8dc_auto as p
from stage8dc_auto import b,np,read,save,fixed,digest,arms
prior=p.out
out=prior.parent/'20261217_阶段8D-C0P2混合路由独立复验'
out.mkdir(exist_ok=True);p.out=b.out=out
policy={'200':'F','400':'T','600':'F'}
def run():
 b.check()
 model=p.train()
 for i,a in enumerate('MQ'):b.h.cfg[b.roles[i]]=arms[a]
 assert arms==read(prior/'protocol.json')['arms']
 fixed(out/'plan.json',dict(policy=policy,arms=arms,model=[np.asarray(v).tolist() for v in model],files={f:digest(Path(__file__).with_name(f)) for f in ['stage8dc0p2.py','stage8dc_auto.py','stage8db.py','stage7b_verified.py']},api=0,design='126 new maps, 3 paired seeds, 1250 ms. H reuses F/T outcomes excluding lookup. Primary H vs both M,Q: each mean >=0.10%, stratified 95% lower >0, all seed positions positive. At least 95% complete T trials at 400. F,T secondary.'))
 data=p.maps('P2',6,1711000000);fp=set(read(out/'mapsP2.json').values())
 for f in [prior/'mapsP.json',*[p.src/f'maps_{t}.json' for t in 'BDE'],*prior.parent.glob('*阶段8[AB]*/plan.json')]:
  v=read(f);assert fp.isdisjoint(v.get('hashes',v).values())
 folder=out/'test';folder.mkdir(exist_ok=True)
 z={a:np.zeros((126,3)) for a in 'MQFT'};done=0
 valid=np.zeros((126,3),bool);n=np.array([len(x) for x in data.values()])
 for i,(k,x) in enumerate(data.items()):
  for j in range(3):
   s=1720000000+(3*i+j)*30000
   order=list(z);random.Random(s).shuffle(order)
   for a in order:
    b.check();f=folder/f'{k}_{s}_{a}.json'
    if a in arms:v=b.unit('test',k,x,s,a,None,arms[a])
    elif f.exists():v=read(f)
    else:
     v=p.choose(x,s,a,model);v.update(seed=s,map=k,arm=a);b.check();save(f,v)
    assert (v['seed'],v['map'],v['arm'])==(s,k,a)
    y=x[v['route']];assert sorted(v['route'])==list(range(len(x))) and abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
    if a=='T':valid[i,j]=all(r['length'] is not None for r in v['trials'])
    z[a][i,j]=v['length'];done+=1;b.status('P2',completed=done,total=1512,map=k)
 z['H']=np.stack([z[policy[str(size)]][i] for i,size in enumerate(n)])
 ix=np.random.default_rng(817).integers(6,size=(10000,6,21))*21+np.arange(21)
 report={'T_complete':valid.mean(),'H_complete':valid[n==400].mean()};passed=[]
 for a in 'HFT':
  ok=a=='F' or report[a+'_complete']>=.95
  for t in 'MQ':
   v=100*(1-z[a].mean(1)/z[t].mean(1));seeds=100*(1-z[a]/z[t]).mean(0)
   ci=np.percentile(v[ix].mean((1,2)),[2.5,97.5])
   report[a+' vs '+t]=dict(mean=v.mean(),ci=ci.tolist(),seeds=seeds.tolist(),by_size={str(u):v[n==u].mean() for u in [200,400,600]})
   ok=ok and v.mean()>=.1 and ci[0]>0 and seeds.min()>0
  if ok:passed.append(a)
 report['passed']=passed;save(out/'summary.json',report)
 b.status('completed',completed=done,total=1512,hybrid_passed='H' in passed)
if __name__=='__main__':
 try:run()
 except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
