import sys,time,json,csv,hashlib,random,os
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage
here=Path(__file__).resolve().parent
base=here.parent/'实验数据存放（标记时间内容）'
dev=base/'20261215_TSP400_阶段5E冻结角色独立复验'
dest=base/'20261215_TSP400_阶段5F自动路由'
dest.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf8'))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,v):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(f)
def table(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerows(rows)
ep=read(dev/'protocol.json')
labels=ep['types']
roles=['radius','radius','radius','radius','split','split','bridge']
def features(x):
    y=x-x.mean(0)
    e,b=np.linalg.eigh(y.T@y)
    r=np.linalg.norm(y,axis=1)
    axis=y@b[:,0]
    ext=linkage(pdist(x),method='single')[:,2]
    return np.array([e[0]/e[1],np.std(r)/r.mean(),np.quantile(r,.1)/np.quantile(r,.9),
        np.mean(axis**4)/np.mean(axis**2)**2,np.std(ext[:-5])/np.mean(ext[:-5]),
        np.log(ext[-1]/ext[-6]),np.log(ext[-2]/ext[-6]),np.log(ext[-3]/ext[-6]),
        np.mean(ext)/r.mean()])
def fit(x,y):
    return np.array([x[y==j].mean(0) for j in range(7)]),x.std(0)
def predict(f,model):
    c,s=model
    return int(np.argmin(np.sum(((c-f)/s)**2,axis=1)))
def train():
    with np.load(dev/'cases.npz') as maps:
        keys=list(ep['hashes'])
        x=np.array([features(maps[k]) for k in keys])
    y=np.array([labels.index(k[3:]) for k in keys])
    assert len(x)==84 and len(set(keys))==84
    pred=[];elapsed=[]
    for i in range(len(x)):
        mask=np.arange(len(x))!=i
        pred.append(predict(x[i],fit(x[mask],y[mask])))
    model=fit(x,y)
    with np.load(dev/'cases.npz') as maps:
        for k in keys:
            pts=maps[k]
            t=time.perf_counter();predict(features(pts),model);elapsed.append(1000*(time.perf_counter()-t))
    rows=[['map','family','prediction','role','predicted_role','aspect','radial_cv','hole','kurtosis','mst_cv','gap1','gap2','gap3','mst_scale']]
    for k,a,b,f in zip(keys,y,pred,x):rows.append([k,labels[a],labels[b],roles[a],roles[b],*f])
    table(dest/'development.csv',rows)
    m=dict(labels=labels,roles=roles,centers=model[0].tolist(),scale=model[1].tolist(),source=digest(dev/'cases.npz'))
    if (dest/'model.json').exists():assert read(dest/'model.json')==m
    else:save(dest/'model.json',m)
    result=dict(family_correct=sum(int(a==b) for a,b in zip(y,pred)),role_correct=sum(roles[a]==roles[b] for a,b in zip(y,pred)),total=len(x),median_ms=np.median(elapsed),confusion=np.bincount(y*7+pred,minlength=49).reshape(7,7).tolist())
    print(result);save(dest/'development.json',result)
if __name__=='__main__':train()
