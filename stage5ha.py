from pathlib import Path
import csv,json,hashlib
import numpy as np
base=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
f=base/'20261215_TSP400_阶段5F自动路由'
g=base/'20261215_阶段5G路由泛化'
out=base/'20261215_阶段5H-A选择收益上限'
out.mkdir(exist_ok=True)
def read(file):return json.loads(file.read_text(encoding='utf-8-sig'))
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def write(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerows(rows)
names=['radius','split','bridge','auto']
metrics=[['panel','method','best_fixed','mean_length','gain_fixed_pct','low','high','gain_auto_pct','low_auto','high_auto']]
details=[['panel','map','type','radius','split','bridge','auto','map_best','type_best','leave_map_out','picks_test_seed_0_1_2','heldout_length','same_type_control']]
families=[['panel','type','best_fixed_in_type','auto','type_best','map_best','heldout','same_type_control','heldout_gain_vs_auto_pct']]
audit=dict(code=sha(Path(__file__)),api_calls=0,solver_calls=0,panels={})
seen=set()
for tag,folder,size in [('F400',f,400),('B200',g/'B200',200),('B600',g/'B600',600),('C400',g/'C400',400)]:
    source=f if folder==f else g
    summary=read(folder/'summary.json')
    types=read(f/'protocol.json')['types'] if folder==f else summary['types']
    T=len(types)
    raw=list(csv.DictReader((folder/'per_seed.csv').open(encoding='utf-8-sig')))
    lookup={(r['map'],int(r['group']),r['arm']):r for r in raw}
    assert len(raw)==len(lookup)==T*12*3*4
    z=np.empty((T,12,3,4));keys=[]
    with np.load(source/'cases.npz') as maps:
        for j,t in enumerate(types):
            for i in range(12):
                key=('' if source==f else tag+'_')+f'{i:02}_{t}'
                keys.append(key);pts=maps[key]
                h=hashlib.sha256(pts.astype('<f8').tobytes()).hexdigest()
                assert h not in seen and pts.shape==(size,2)
                seen.add(h)
                for s in range(3):
                    b=read(folder/f'{key}_{s}.json')
                    for a,n in enumerate(names):
                        r=lookup.pop((key,s,n));v=b['data'][n];route=v['route']
                        assert r['type']==t and int(r['seed'])==b['seed'] and sorted(route)==list(range(size))
                        x=pts[route]
                        l=np.linalg.norm(x-np.roll(x,1,0),axis=1).sum()
                        assert abs(l-float(r['length']))<1e-7 and abs(l-min(y for t0,y in v['events']))<1e-7
                        assert max(t0 for t0,y in v['events'])+v['selection']<=1.25000000001
                        z[j,i,s,a]=l
    assert not lookup
    fixed=z[:,:,:,:3];m=fixed.mean(2);auto=z[:,:,:,3].mean(2)
    best=m.mean((0,1)).argmin();ref=m[:,:,best]
    assert names[best]==summary['best']
    assert np.allclose(z.mean((1,2)),summary['means'])
    bytype=m.mean(1).argmin(1);bymap=m.argmin(2)
    loo=(m.sum(1,keepdims=True)-m).argmin(2)
    j,i,s=np.indices((T,12,3))
    picks=(fixed.sum(2,keepdims=True)-fixed).argmin(3)
    held=fixed[j,i,s,picks].mean(2)
    control=np.mean([fixed[j,i,s,np.roll(picks,k,axis=1)].mean(2) for k in range(1,12)],axis=0)
    def choose(c):return m[np.arange(T)[:,None],np.arange(12),c]
    methods=dict(auto=auto,oracle_type=choose(bytype[:,None]),oracle_map=m.min(2),oracle_seed=fixed.min(3).mean(2),heldout_seed=held,other_map_same_type=control,leave_one_map_out=choose(loo))
    assert methods['oracle_seed'].mean()<=methods['oracle_map'].mean()<=methods['oracle_type'].mean()+1e-12
    rng=np.random.default_rng(516815)
    draw=rng.integers(12,size=(10000,T,12))
    def resample(a):return a[np.arange(T)[:,None],draw].mean((1,2))
    def gains(a,b):
        return [100*(1-a.mean()/b.mean()),*np.percentile(100*(1-resample(a)/resample(b)),[2.5,97.5])]
    print(tag,names[best],len(raw))
    for label,a in methods.items():
        vals=gains(a,ref)+gains(a,auto)
        metrics.append([tag,label,names[best],a.mean(),*vals])
        print(label,np.round(vals,4))
    print('within_type',np.round(gains(held,control),4))
    audit['panels'][tag]=dict(rows=len(raw),csv=sha(folder/'per_seed.csv'),heldout_vs_control=gains(held,control))
    for j,t in enumerate(types):
        families.append([tag,t,names[bytype[j]],*[a[j].mean() for a in (auto,methods['oracle_type'],m.min(2),held,control)],100*(1-held[j].mean()/auto[j].mean())])
        for i in range(12):
            details.append([tag,keys[j*12+i],t,*m[j,i],auto[j,i],names[bymap[j,i]],names[bytype[j]],names[loo[j,i]],'|'.join(names[k] for k in picks[j,i]),held[j,i],control[j,i]])
assert len(seen)==288
write('metrics.csv',metrics);write('per_map.csv',details);write('by_type.csv',families)
(out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
