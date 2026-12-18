import sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8c import b,g,np,read,save,fixed,digest,src,m,out as old
prev=old.parent/'20261217_阶段8D-C0互补提名复验'
out=old.parent/'20261217_阶段8D-C0R独立复验'
out.mkdir(exist_ok=True);b.out=out
arms=read(prev/'plan.json')['arms']
assert arms['M']==m
def run():
 b.check()
 maps={f'R{i}_{n}_{label}':g.generate(n,label,1541000000+10000*i+j*100+a) for i in range(6) for j,n in enumerate([200,400,600]) for a,label in enumerate(g.labels)}
 fp={k:g.p.base.fingerprint(x) for k,x in maps.items()}
 assert len(set(fp.values()))==126
 for hashes in [read(old/'plan.json')['hashes'],read(prev/'plan.json')['hashes'],*[read(src/f'maps_{s}.json') for s in 'BDE'],*[read(p).get('hashes',{}) for p in old.parent.glob('*阶段8[AB]*/plan.json')]]:
  assert not set(fp.values())&set(hashes.values())
 fixed(out/'plan.json',dict(script=digest(Path(__file__)),hashes=fp,arms=arms,api=0,gate='held gain >=0.10%, lower CI >0, all seed positions positive, solo mean >=-0.5%, worst >=-3%'))
 if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**maps)
 z={k:np.zeros((126,3)) for k in arms};done=0
 for i,(k,x) in enumerate(maps.items()):
  for j in range(3):
   s=1550000000+(3*i+j)*30000
   for a in ('MQ' if (i+j)%2 else 'QM'):
    z[a][i,j]=b.unit('test',k,x,s,a,None,arms[a])['length']
    done+=1;b.status('R',completed=done,total=756,map=k)
  print(i+1,k,flush=True)
 x=z['Q'];y=z['M'];delta=y-x
 pick=delta.sum(1)[:,None]-delta>1e-10
 solo=100*(1-x.mean(1)/y.mean(1));v=100*(1-np.where(pick,x,y).mean(1)/y.mean(1))
 seeds=(100*np.where(pick,delta/y,0)).mean(0)
 ix=np.random.default_rng(817).integers(6,size=(10000,6,21))*21+np.arange(21)
 ci=np.percentile(v[ix].mean((1,2)),[2.5,97.5])
 ok=bool(v.mean()>=.1 and ci[0]>0 and seeds.min()>0 and solo.mean()>=-.5 and solo.min()>=-3)
 save(out/'summary.json',dict(passed=ok,solo=solo.mean(),worst=solo.min(),oracle=solo.clip(0).mean(),held=v.mean(),interval=ci.tolist(),seeds=seeds.tolist(),by_size=v.reshape(6,3,7).mean((0,2)).tolist()))
 b.status('completed',completed=done,total=756,passed=ok)
if __name__=='__main__':
 try:run()
 except BaseException as e:b.status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
