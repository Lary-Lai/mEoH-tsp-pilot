from pathlib import Path
import numpy as np,json,csv
root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'/'20261215_TSP400_阶段5D独立分工'
read=lambda f:json.loads((root/f).read_text(encoding='utf8'))
p=read('protocol.json')
names=p['names'];types=p['types'];cap=p['cap']
maps=np.load(root/'cases.npz')
z=np.zeros((5,7,2,4,4))
rows=[]
for i in range(5):
 for j,t in enumerate(types):
  key=f'{i}_{t}'
  for g in range(2):
   data=read(f'{key}_{g}.json')
   assert data['key']==key and data['seed']==71150000+(i*7+j)*1000+g*500000
   for k,n in enumerate(names):
    a=data['data'][n];r=a['route'];x=maps[key][r]
    assert sorted(r)==list(range(400))
    length=np.linalg.norm(x-np.roll(x,1,0),axis=1).sum()
    assert abs(length-a['length'])<1e-6 and abs(length-a['events'][-1][1])<.0001
    assert all(0<=s<=cap for s,l in a['events'])
    hit=next((s for s,l in a['events'] if l<=data['target']),None)
    assert hit==a['hit']
    z[i,j,g,k]=[length,hit if hit!=None else cap,float(hit!=None),a['elapsed']]
    rows.append([key,'screen' if i<2 else 'validation',t,data['seed'],data['target'],n,*z[i,j,g,k]])
assert len(set(r[3] for r in rows))==70
with (root/'per_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['map','set','dist','seed','target','candidate','length','capped_seconds','hit','elapsed']);w.writerows(rows)
picks=z[:2,:,:,:,0].mean((0,2)).argmin(1)
v=z[2:]
winners=v[:,:,:,:,0].mean(0).argmin(2)
stable=[names[k] for j,k in enumerate(picks) if np.all(winners[j]==k)]
fixed=v[:,:,:,:,0].mean((0,1,2)).argmin()
selected=np.stack([v[:,j,:,k,:] for j,k in enumerate(picks)],axis=1)
rng=np.random.default_rng(5615)
def compare(a,b):
 a=a.mean(2);b=b.mean(2)
 idx=rng.integers(len(a),size=(10000,*a.shape))
 f=lambda x:x[idx,np.arange(x.shape[1])].mean((1,2))
 return [float((1-a.mean()/b.mean())*100),*np.percentile(100*(1-f(a)/f(b)),[2.5,97.5])]
gain=compare(selected[:,:,:,0],v[:,:,:,fixed,0])
res=dict(validation_mean=v.mean((0,1,2)).tolist(),names=names,types=types,by_type=v.mean((0,2)).tolist(),picks=[names[k] for k in picks],winners=[[names[k] for k in pair] for pair in winners],stable=stable,best_fixed=names[fixed],router=gain,passed=bool(len(set(stable))>=2 and gain[1]>0),max_elapsed=z[...,3].max())
for tag,d in [('classic',v[:,:4]),('extra',v[:,4:]),('all',v)]:
 res[tag]=dict(radius_vs_density=compare(d[:,:,:,1,0],d[:,:,:,0,0]),radius_time_vs_density=compare(d[:,:,:,1,1],d[:,:,:,0,1]),bridge_vs_split=compare(d[:,:,:,3,0],d[:,:,:,2,0]),bridge_vs_radius=compare(d[:,:,:,3,0],d[:,:,:,1,0]))
(root/'summary.json').write_text(json.dumps(res,indent=2))
print({k:v for k,v in res.items() if k!='by_type'})
print(v.mean((0,2))[:,:,0].round(4))
