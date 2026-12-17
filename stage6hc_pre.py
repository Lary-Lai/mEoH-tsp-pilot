import sys,csv,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6g import out as src,roles,np,read,save,table,fixed,digest,gain
out=src.parent/'20261216_阶段6HC预试跑固定选优'
out.mkdir(exist_ok=True)
keys=sorted(read(src/'protocol.json')['hashes'])
pools=[(0,)+s for n in (1,2,3) for s in itertools.combinations([1,2,3],n)]
times=[10,25,50,100,150]
def rows(t,s):
    with (src/(t+'_'+s+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
if __name__=='__main__':
    fixed(out/'plan.json',dict(roles=roles,source=digest(src/'protocol.json'),api=0,design='6H-C pretrial only. One choice by minimum tour at cutoff per seed. Ignore missing, fallback R0 if none. Budget 1250 ms. Replay resumed winner at 1250-(K-1)t, ideal zero dispatch overhead. A84 selects max mean gain over R0 among pools containing R0 with >=95% complete races on A. B126 historical holdout only. C4 if B complete >=95%, >=0.1% vs both fixed and addQ, positive lower bounds and seed means. No dynamic switching.',times=times,pools=[list(s) for s in pools]))
    grid=sorted(set(times+[1250]+[1250-n*t-d for n in (1,2,3) for t in times for d in (0,1,5,10)]))
    z=np.full((210,3,4,len(grid)),np.inf)
    data={(v['map'],v['role'],int(v['seed'])):float(v['length']) for t in 'AB' for v in rows(t,'solves')}
    assert len(data)==2520
    for i,k in enumerate(keys):
        for j in range(3):
            for a in range(4):
                v=read(src/k[0]/f'{k}_{j}_{a}.json')
                assert v['key']==k and v['role']==roles[a] and v['length']==data[k,roles[a],v['seed']]
                if a==0:s=v['seed']
                assert v['seed']==s
                for stamp,l in v['events']:
                    assert 0<=stamp<=1.25
                    z[i,j,a]=np.minimum(z[i,j,a],np.where(np.array(grid)>=stamp*1000,l,np.inf))
                assert z[i,j,a,-1]==v['length']
        if i%42==41:print(i+1,flush=True)
    ref={v['map']:[float(v['seed'+str(j)]) for j in range(3)] for t in 'AB' for v in rows(t,'replay') if v['policy']=='addQ'}
    np.savez(out/'replay.npz',z=z,grid=grid,keys=keys,ref=np.array([ref[k] for k in keys]))
