from pathlib import Path
import numpy as np,json,csv,hashlib
from scipy.spatial.distance import cdist
from scipy.cluster.vq import kmeans2
root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
src=root/'20261215_TSP400_阶段5B密度结构互补'
out=root/'20261215_TSP400_阶段5C补充_构造分工'
out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(src/'protocol.json')
audit=read(root/'20261215_TSP400_阶段5C互补性诊断/audit.json')
for f in ('cases.npz','protocol.json'):
    assert sha(src/f)==audit['inputs'][str(src/f)]
names=['near','radius','split','strip']
dist=['uniform','cluster3','cluster5','anisotropic']
protocol=dict(code=sha(Path(__file__)),source=sha(src/'protocol.json'),api_calls=0,
  primary='Shortest mean tour after up to 16 common candidate 2-opt moves. Select by distribution on screen A. Compare with screen A overall winner and confirm best fixed. Require two distinct winners across types with same wins on confirm A,B and positive lower 95% paired map gain vs confirm best fixed. Exploratory, no time claims.',
  seeds='A original B +10000000',names=names)
if (out/'plan.json').exists():assert read(out/'plan.json')==protocol
(out/'plan.json').write_text(json.dumps(protocol,indent=2))
def greedy(w,ids,start):
    free=np.zeros(400,bool);free[ids]=True
    r=[start];free[start]=False
    for _ in range(len(ids)-1):
        j=np.where(free,w[r[-1]],np.inf).argmin()
        r.append(j);free[j]=False
    return np.array(r)
def build(k,x,d,seed):
    rng=np.random.default_rng(seed)
    start=rng.integers(400)
    if k==0:return greedy(d,np.arange(400),start)
    if k==1:
        radius=np.partition(d,10,axis=1)[:,10]
        return greedy(d/(radius[None,:]**.35),np.arange(400),start)
    if k==2:
        _,labels=kmeans2(x,5,iter=10,minit='++',seed=int(seed))
        blocks=[]
        for label in np.unique(labels):
            ids=np.flatnonzero(labels==label)
            blocks.append(greedy(d,ids,start if start in ids else rng.choice(ids)))
        r=blocks.pop(0)
        for b in blocks:
            best=np.inf
            for a in (b,b[::-1]):
                u,v=np.roll(r,-1),np.roll(a,-1)
                cost=d[np.ix_(r,v)]+d[np.ix_(u,a)]-d[r,u,None]-d[a,v][None,:]
                i,j=np.unravel_index(cost.argmin(),cost.shape)
                if cost[i,j]<best:
                    best=cost[i,j];joined=np.r_[np.roll(r,-i-1),np.roll(a,-j-1)]
            r=joined
        return r
    y=x@np.linalg.eigh(np.cov(x.T))[1]
    width=np.sqrt(np.prod(np.ptp(y,axis=0))/400)*1.8
    strip=np.floor((y[:,0]-y[:,0].min())/width+rng.random()).astype(int)
    return np.lexsort((np.where(strip%2,y[:,1],-y[:,1]),strip))
def polish(r,d,near):
    pos=np.empty(400,int)
    for _ in range(16):
        pos[r]=np.arange(400)
        nxt=np.roll(r,-1)
        a=near[r];b=nxt[pos[a]]
        delta=d[r[:,None],a]+d[nxt[:,None],b]-d[r,nxt][:,None]-d[a,b]
        i,k=np.unravel_index(delta.argmin(),delta.shape)
        if delta[i,k]>=-1e-12:break
        i,j=sorted([i,pos[a[i,k]]])
        r[i+1:j+1]=r[i+1:j+1][::-1]
    return r
archive=np.load(src/'cases.npz')
parts={}
for batch,cases in plan['maps'].items():
    part=batch.rstrip('0123456789')
    for c in cases:
        m=c['id'];x=archive[m].astype('<f8')
        assert hashlib.sha256(x.tobytes()).hexdigest()==c['coordinate_sha256']
        d=cdist(x,x);near=d.argsort(1)[:,1:17]
        length=lambda r:d[r,np.roll(r,1)].sum()
        path=out/(m+'.json')
        if not path.exists():
            rows=[]
            for g in range(2):
                for s in c['solver_seeds']:
                    seed=s+g*10000000
                    hist=read(src/part/'raw'/f'{m}_{s}_density_fast.json')['row']
                    assert hist['identity']['coordinate_sha256']==c['coordinate_sha256']
                    ref=hist['result']['returned']['objective']
                    for k in range(4):
                        r=build(k,x,d,seed)
                        raw=length(r);r=polish(r,d,near)
                        assert np.array_equal(np.sort(r),np.arange(400)) and length(r)<=raw+1e-9
                        rows.append([g,seed,k,raw,length(r),ref if not g else None,r.tolist()])
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(rows));temp.replace(path)
        rows=read(path)
        scores=np.array([r[4] for r in rows]).reshape(2,-1,4).mean(1)
        ref=np.mean([r[5] for r in rows if not r[0]])
        parts.setdefault(part,[]).append((c['dist'],scores,ref))
    print(batch,flush=True)
def arrays(part):
    return np.array([[z for t,z,b in parts[part] if t==a] for a in dist])
train=arrays('screen')[:,:,0].mean(1)
picks=train.argmin(1);fixed=train.mean(0).argmin()
z=arrays('confirm');idx=np.arange(4)
ref=np.array([[b for t,w,b in parts['confirm'] if t==a] for a in dist])
best=z.mean((0,1,2)).argmin()
selected=np.stack([z[i,:,:,picks[i]] for i in idx])
rng=np.random.default_rng(5015)
draw=rng.integers(12,size=(10000,4,12))
def compare(base):
    a=selected.mean(2)
    ratio=lambda x,y:100*(1-x.mean((-2,-1))/y.mean((-2,-1)))
    return [float(ratio(a,base)),*np.percentile(ratio(a[idx[:,None],draw],base[idx[:,None],draw]),[2.5,97.5])]
wins=z.mean(1).argmin(2)
stable=[names[picks[i]] for i in idx if all(wins[i]==picks[i])]
gain=compare(z[:,:,:,best].mean(2))
res=dict(names=names,dist=dist,screen=train.tolist(),picks=picks.tolist(),fixed=int(fixed),best=int(best),confirm=z.mean(1).tolist(),wins=wins.tolist(),stable=stable,vs_screen=compare(z[:,:,:,fixed].mean(2)),vs_best=gain,vs_density_A=100*(1-selected[:,:,0].mean()/ref.mean()),passed=bool(len(set(stable))>=2 and gain[1]>0))
(out/'summary.json').write_text(json.dumps(res,indent=2))
print(res)
