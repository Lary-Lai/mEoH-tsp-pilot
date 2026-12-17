import sys,os,time,json,hashlib,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_density_roles as old
from run_stage3d import coords
from scipy.spatial.distance import cdist
from scipy.cluster.vq import kmeans2
from scipy.cluster.hierarchy import linkage,fcluster
p,np=old.p,old.np
source=Path(__file__).with_name('c_tsp400_stage5c_plus.py')
import ast
tree=ast.parse(source.read_text(encoding='utf-8-sig'))
tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('greedy','build','polish')]
exec(compile(tree,str(source),'exec'))
out=old.OUT.with_name('20261215_TSP400_阶段5D独立分工')
out.mkdir(exist_ok=True)
plan=p.read(old.PLAN)
cap=plan['return_caps']['fast']
plan['return_caps']['quality']=cap
names=['density','radius','split','bridge']
types=['uniform','cluster3','cluster5','anisotropic','annular','parallel_corridors','separated']
def bridge(x,d,seed):
    rng=np.random.default_rng(seed)
    link=linkage(x,method='single')
    gaps=link[-10:,2]/link[-11:-1,2]
    count=11-int(gaps.argmax()) if gaps.max()>1.45 else 3
    labels=fcluster(link,count,criterion='maxclust')
    blocks=[]
    for label in np.unique(labels):
        ids=np.flatnonzero(labels==label)
        blocks.append(greedy(d,ids,rng.choice(ids)))
    r=blocks.pop(np.argmax(list(map(len,blocks))))
    while blocks:
        i=min(range(len(blocks)),key=lambda i:d[np.ix_(r,blocks[i])].min())
        b=blocks.pop(i)
        best=np.inf
        for a in (b,b[::-1]):
            u,v=np.roll(r,-1),np.roll(a,-1)
            cost=d[np.ix_(r,v)]+d[np.ix_(u,a)]-d[r,u,None]-d[a,v][None,:]
            i,j=np.unravel_index(cost.argmin(),cost.shape)
            if cost[i,j]<best:
                best=cost[i,j];joined=np.r_[np.roll(r,-i-1),np.roll(a,-j-1)]
        r=joined
    return r
def case(t,s):
    if t!='separated':return coords(400,t,s)
    rng=np.random.default_rng(s)
    centers=np.array([[.17,.17],[.83,.17],[.5,.82],[.5,.45],[.15,.8]])[:rng.integers(3,6)]
    return np.clip(centers[rng.integers(len(centers),size=400)]+rng.normal(0,.035,(400,2)),0,1)
def run(name,x,s,target):
    start=time.perf_counter()
    if name=='density':
        a=old.trajectory(x,s,dict(plan['configs']['density'],return_mode='quality'),aco,dict(target=target,baseline=target),plan)
        assert not a['algorithm_error']
        ev=[(v['seconds'],v['objective']) for v in a['events']]
        route=a['routes'][a['returned']['route_key']]
    else:
        d=cdist(x,x);near=d.argsort(1)[:,1:17]
        ev=[];i=0
        while time.perf_counter()-start<cap:
            r=bridge(x,d,s+i) if name=='bridge' else build(names.index(name),x,d,s+i)
            r=polish(r,d,near);l=d[r,np.roll(r,-1)].sum()
            t=time.perf_counter()-start
            if t<=cap and (not ev or l<ev[-1][1]):
                route=r.tolist();ev.append((t,l))
            i+=1
    elapsed=time.perf_counter()-start
    assert sorted(route)==list(range(400))
    length=np.linalg.norm(x[route]-np.roll(x[route],1,0),axis=1).sum()
    assert abs(length-ev[-1][1])<.0001
    return dict(length=length,hit=next((t for t,l in ev if l<=target),None),route=route,events=ev,elapsed=elapsed)
solve,aco=p.base.previous.search.old.roco.old.fd.fc.setup()
p.torch.set_num_threads(1)
engine=p.base.previous.engine
engine.source=lambda cid:Path(plan['references'][cid])
model=engine.model('SO_05')
def goal(x,s):return solve(x,s+plan['target_seed_offset'],model,aco,max_iterations=plan['target_iterations'])['trace'][-1]['objective']
def check():
    if (out/'STOP').exists() or p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
check()
x=case('uniform',71230001)
target=goal(x,71100001)
print('warmup',target,flush=True)
for name in names:print(name,run(name,x,71100001,target)['length'],flush=True)
maps={f'{i}_{t}':case(t,88120000+i*100+j) for i in range(5) for j,t in enumerate(types)}
hashes={k:p.base.fingerprint(x) for k,x in maps.items()}
assert len(set(hashes.values()))==35
for folder in [old.OUT,old.previous.OUT,old.prior.OUT]:
    with np.load(folder/'cases.npz') as f:assert not set(hashes.values()).intersection(p.base.fingerprint(f[k]) for k in f.files)
protocol=dict(code=p.sha(Path(__file__)),previous=p.sha(old.PLAN),source=p.sha(source),hashes=hashes,types=types,names=names,cap=cap,api_calls=0,
design='5 maps/type, two paired seeds, first 2 maps screen, last 3 validation. Equal deadline, best completed move, restart 5C methods. SO05 60 rounds. Require two different screen winners replicated per type on both validation seeds and positive 95% paired stratified map lower gain vs validation best fixed. Time to target capped, diagnostic only.')
if (out/'protocol.json').exists():assert p.read(out/'protocol.json')==protocol
else:
    np.savez(out/'cases.npz',**maps);p.write(out/'protocol.json',protocol)
for i,(key,x) in enumerate(maps.items()):
    for g in range(2):
        check()
        file=out/f'{key}_{g}.json'
        if file.exists():continue
        s=71150000+i*1000+g*500000
        target=goal(x,s)
        order=names.copy();random.Random(i+15).shuffle(order)
        if g:order.reverse()
        data={}
        for name in order:
            check()
            data[name]=run(name,x,s,target)
        check()
        p.write(file,dict(key=key,seed=s,target=target,data=data))
        print(2*i+g+1,key,flush=True)
