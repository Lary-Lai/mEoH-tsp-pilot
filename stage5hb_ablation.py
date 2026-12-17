from pathlib import Path
import csv,numpy as np
out=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'/'20261215_阶段5H-B规模与特征验证'
r=list(csv.reader((out/'features.csv').open(encoding='utf-8-sig')))[1:]
A=np.array([row[3:] for row in r],float)
tag,key,fam=[np.array([row[j] for row in r]) for j in range(3)]
P=np.eye(7)[A[:,1].astype(int)];s=np.log2(A[:,[0]]/400)
L=A[:,2:5];Y=100*(L/L.mean(1,keepdims=True)-1)
F=A[:,6:];valid=tag!='C400';idx=np.arange(len(L));strata=np.char.add(tag,fam)
rng=np.random.default_rng(561517)
groups=dict(full=[],density=list(range(9,16)),direction=list(range(16,20)),connectivity=list(range(20,24)),old9=list(range(9)),new15=list(range(9,24)))
def score(tr,ts):
 z=(F-F[tr].mean(0))/F[tr].std(0)
 picks=[]
 for remove in groups.values():
  x=np.c_[P,np.delete(z,remove,axis=1)]
  x=np.c_[x,s,x*s];x-=x[tr].mean(0);a=x[tr];u=Y[tr].mean(0)
  coef=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(Y[tr]-u))
  picks.append((x[ts]@coef+u).argmin(1))
 return np.array(picks).T
choices=np.empty((10,len(L),len(groups)),int)
for rep in range(10):
 fold=np.full(len(L),-1)
 for st in sorted(set(strata[valid])):fold[idx[strata==st]]=rng.permutation(12)%6
 for j in range(6):choices[rep,fold==j]=score(valid&(fold!=j),fold==j)
choices[:,~valid]=score(valid,~valid)
length=L[idx[None,:,None],choices]
data=[['removed','cv_full_gain_pct','cv_positive_repeats','novel_full_gain_pct','spiral_full_gain_pct','spiral_split_count']]
for j,n in enumerate(groups):
 delta=100*(1-length[:,:,0]/length[:,:,j])
 data.append([n,delta[:,valid].mean(),int((delta[:,valid].mean(1)>0).sum()),delta[0,~valid].mean(),delta[0,fam=='spiral'].mean(),int((choices[0,fam=='spiral',j]==1).sum())])
 print(data[-1])
with (out/'feature_ablation.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(data)
