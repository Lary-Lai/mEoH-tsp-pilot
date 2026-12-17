from pathlib import Path
import sys,random,time,os,warnings,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage6night as h
from stage6night import b,g,c,read,save,table,np,digest,gain
from scipy.stats import spearmanr
out=c.base/'20261216_阶段6F强参照与精修消融'
out.mkdir(exist_ok=True)
def fixed(path,v):
    if path.exists():assert read(path)==v
    else:save(path,v)
def analyze():
    fixed(out/'design.json',dict(api_calls=0,primary='6D two strongest distinct Q configs as anchor. Among remaining unique proposals, compare Q, cross-fitted C and weighted C (double weight on top quartile of pool regret relative to best available per map). Freeze before testing. Compare on independent maps, no retuning.'))
    ids=[r['id'] for r in csv.DictReader((h.out/'lineage.csv').open(encoding='utf-8-sig'))]
    configs=read(h.out/'freeze.json')['configs'];objs=read(h.out/'objectives.json')
    assert len(set(ids))==len(ids)==81
    maps=b.maps_for('dev',2)
    refs=['radius','split','radius_relocate','near_deep']
    names=refs+ids
    L=[];X=[];S=[]
    with np.load(b.out/'cases.npz') as archive:
        for i,(key,x) in enumerate(maps.items()):
            assert np.array_equal(x,archive[key])
            seed=601000000+i*40000
            row=[]
            for n in names:
                v=read(b.out/'dev'/f'{key}_0_{n}.json' if n in refs else h.out/'search'/f'{key}_{seed}_{n}.json')
                assert v['seed']==seed and v['selected']==n and v.get('key',v.get('map'))==key
                assert max(t for t,l in v['events'])<=1.250000001 and abs(v['length']-min(l for t,l in v['events']))<1e-7
                assert sorted(v['route'])==list(range(len(x)))
                y=x[v['route']];assert abs(v['length']-np.linalg.norm(y-np.roll(y,1,0),axis=1).sum())<1e-7
                row.append(v['length'])
            L.append(row);X.append(c.inputs(x,4));S.append([np.log2(len(x)/400)])
    L,X,S=map(np.array,(L,X,S));ix=np.arange(len(L));P=np.empty_like(L)
    y=100*(L/L[:,1,None]-1)
    for j in (0,1):
        te=ix//21==j
        P[te]=c.infer(4,X[te],S[te],c.fit(4,X[~te],S[~te],y[~te]))
    Q=gain(L,L[:,0,None]).mean(0)
    unique={}
    for j in range(4,len(names)):unique.setdefault(json.dumps(configs[names[j]],sort_keys=True),j)
    order=sorted(unique.values(),key=lambda j:-Q[j]);pool=order[:2]
    common=order[2:]
    rows=[['pool','id','Q','C','weighted_C','oracle','selection_count','pareto']]
    summary={}
    for label,base,candidates in [('original81',[1],list(range(4,len(names)))),('split',[1],common),('6B',[1,2,3],common),('6D',pool,common)]:
        cur=L[ix,b.pick(P,base)]
        regret=cur/L[:,order].min(1)-1
        weight=1+(regret>=np.quantile(regret,.75)).astype(int)
        a=[]
        for j in candidates:
            picks=b.pick(P,base+[j])
            d=gain(L[ix,picks],cur)
            a.append([Q[j],d.mean(),np.average(d,weights=weight),np.maximum(0,gain(L[:,j],L[:,base].min(1))).mean(),int((picks==j).sum())])
            if label=='original81':assert np.allclose(objs[names[j]],a[-1][:2],atol=1e-7)
        a=np.array(a);front=h.ma.front_indices(-a[:,:2])
        for i,j in enumerate(candidates):rows.append([label,names[j],*a[i],i in front])
        winners={k:names[candidates[a[:,col].argmax()]] for col,k in enumerate(['Q','C','weighted'])}
        summary[label]=dict(pool=[names[j] for j in base],count=len(candidates),rho=float(spearmanr(a[:,0],a[:,1])[0]),front=[names[candidates[i]] for i in front],winners=winners,positive=int((a[:,1]>0).sum()),maxC=a[:,1].max())
        print(label,summary[label],flush=True)
    table(out/'scores.csv',rows);save(out/'6A_recheck.json',summary)
    chosen=summary['6D'];roles=list(dict.fromkeys(chosen['pool']+list(chosen['winners'].values())))
    ind=[names.index(n) for n in roles]
    model=c.fit(4,X,S,y[:,ind])
    fixed(out/'freeze.json',dict(roles=roles,anchors=chosen['pool'],nominations=chosen['winners'],configs={n:configs[n] for n in roles},model={k:v.tolist() for k,v in model.items()},unique=len(order),source=digest(h.out/'freeze.json'),analysis=digest(Path(__file__))))
if __name__=='__main__':analyze()
