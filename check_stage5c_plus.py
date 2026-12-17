import numpy as np,json,csv
from pathlib import Path
p=Path.cwd().parent/'实验数据存放（标记时间内容）'
src=p/'20261215_TSP400_阶段5B密度结构互补'
out=p/'20261215_TSP400_阶段5C补充_构造分工'
a=np.load(src/'cases.npz')
read=lambda f:json.loads(f.read_text(encoding='utf8'))
rows=[]
for m in sorted(a.files):
 x=a[m].astype(float)
 def cost(r):
  assert sorted(r)==list(range(400))
  return np.linalg.norm(x[r]-np.roll(x[r],1,0),axis=1).sum()
 for g,s,k,raw,l,b,r in read(out/(m+'.json')):
  assert abs(cost(r)-l)<1e-7
  if not g and not k:
   t=read(src/m.split('_')[0][:-2]/'raw'/f'{m}_{s}_density_fast.json')['row']['result']
   assert abs(cost(t['routes'][t['returned']['route_key']])-b)<1e-4
  rows.append([m,g,s,['near','radius','split','strip'][k],raw,l,b])
assert len(rows)==1536
with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['map','group','seed','algorithm','initial','final','density_fast_A']);w.writerows(rows)
for d in ['uniform','cluster3','cluster5','anisotropic','']:
 z=np.array([r[4:6] for r in rows if r[0].startswith('confirm') and d in r[0]]).reshape(-1,4,2)
 print(d,z.mean(0).round(4),np.bincount(z[:,:,1].argmin(1),minlength=4))
a1=np.array([[r[5],r[6]] for r in rows if r[0].startswith('confirm') and not r[1] and r[3]=='radius'])
print(a1.mean(0),1-a1[:,0].mean()/a1[:,1].mean())
