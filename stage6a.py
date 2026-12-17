from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage5hc as c
from stage5f_router import base,dest,read,save,digest,table,np,csv
g=c.g;hd=base/'20261215_阶段5H-D冻结独立复验'
out=base/'20261215_阶段6A质量与互补收益'
out.mkdir(exist_ok=True)
A=c.arms
plan=dict(primary='For each singleton anchor, compare two additions. Q=mean percentage reduction vs frozen radius. C=mean positive part of per-map percentage reduction vs anchor. Nominate on F400+B200+B600. Compare choices with frozen G4 on 5HD standard; G3 sensitivity, OOD separate. Also compare cross-fit predicted marginal gains.',cost='fixed arm traces, truncate using recorded full router selection time on HD; no selector charge on dev. Not new end-to-end runs.',api_calls=0,solver_calls=0)
save(out/'protocol.json',plan)
assert all(digest(Path(k))==v for k,v in read(hd/'protocol.json')['files'].items())
audit=read(base/'20261215_阶段5H-A选择收益上限'/'audit.json')
def records(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def gain(x,b):return 100*(1-x/b)
def evaluate_matrix(L,pred):
    res={}
    for a in range(3):
        for j in range(3):
            if a==j:continue
            q=gain(L[:,j],L[:,0]);oracle=np.maximum(0,gain(L[:,j],L[:,a]))
            picked=np.where(pred[:,j]<pred[:,a],j,a)
            route=L[np.arange(len(L)),picked]
            res[a,j]=(q,oracle,route)
    return res
seen=set();ys=[];pts=[];strata=[]
for tag,path in [('B200',g/'B200'),('F400',dest),('B600',g/'B600')]:
    f=path/'per_seed.csv';assert digest(f)==audit['panels'][tag]['csv']
    data=records(f);lut={(r['map'],int(r['group']),r['arm']):r for r in data}
    assert len(lut)==len(data)==1008
    with np.load((dest if path==dest else g)/'cases.npz') as maps:
        for key in sorted(set(r['map'] for r in data)):
            x=maps[key];seen.add(x.tobytes());pts.append(x);strata.append(tag+lut[key,0,A[0]]['type'])
            z=[]
            for s in range(3):
                v=[lut[key,s,k] for k in A];assert len(set(r['seed'] for r in v))==1
                z.append([float(r['length']) for r in v])
            ys.append(np.mean(z,axis=0))
assert len(seen)==len(ys)==252
L=np.array(ys);strata=np.array(strata)
Y=100*(L/L.mean(1,keepdims=True)-1);scale=np.log2(np.array([len(x) for x in pts])[:,None]/400)
X=np.array([c.inputs(x,4) for x in pts])
rng=np.random.default_rng(6151215);cv=[]
for rep in range(10):
    fold=np.empty(252,int);pr=np.empty_like(L)
    for k in sorted(set(strata)):fold[strata==k]=rng.permutation(12)%6
    for k in range(6):
        tr=fold!=k
        pr[~tr]=c.infer(4,X[~tr],scale[~tr],c.fit(4,X[tr],scale[tr],Y[tr]))
    cv.append(evaluate_matrix(L,pr))
nom={};sc=[['anchor','addition','Q_vs_radius','ideal_C','crossfit_G4_C','pareto_Q_ideal','pareto_Q_crossfit']]
for a in range(3):
    options=[j for j in range(3) if j!=a]
    scores={j:[cv[0][a,j][0].mean(),cv[0][a,j][1].mean(),np.mean([gain(v[a,j][2],L[:,a]) for v in cv])] for j in options}
    nom[A[a]]={key:A[max(options,key=lambda j:scores[j][i])] for i,key in enumerate(['Q','ideal','crossfit'])}
    for j in options:
        front=[not any(scores[k][0]>=scores[j][0] and scores[k][i]>=scores[j][i] and (scores[k][0]>scores[j][0] or scores[k][i]>scores[j][i]) for k in options) for i in (1,2)]
        sc.append([A[a],A[j],*scores[j],*front]);print(sc[-1])
save(out/'nominations.json',nom);table(out/'development.csv',sc)
models={k:{a:np.array(v) for a,v in read(hd/(k+'.json')).items()} for k in ('G4','G3')}
lut={(r['map'],int(r['group']),r['arm']):r for r in records(hd/'per_seed.csv')}
assert len(lut)==5184
validation=[['panel','router','anchor','addition','Q_vs_radius','ideal_C','routed_C','low','high','gain_vs_Q_pair','low','high','selected_maps']]
details=[['panel','router','map','anchor','addition','chosen','pair_length','anchor_length','ideal_C','routed_C']]
marg=[['panel','router','added_last','ideal_C','routed_C','low','high','maps_selected']]
with np.load(hd/'cases.npz') as maps:
    arrays={};keys=list(read(hd/'protocol.json')['maps'])
    for key in keys:
        x=maps[key];assert x.tobytes() not in seen;seen.add(x.tobytes())
        raw=[read(hd/'raw'/f'{key}_{s}.json')['data'] for s in range(3)]
        for k,b in models.items():
            h=int(k[1]);pred=c.infer(h,c.inputs(x,h)[None,:],np.array([[np.log2(len(x)/400)]]),b)[0]
            l=[];adj=[]
            for s,v in enumerate(raw):
                assert v[k]['choice']==A[pred.argmin()]
                l.append([float(lut[key,s,n]['length']) for n in A])
                adj.append([min(y for t,y in v[n]['events'] if t+v[k]['selection']<=1.25) for n in A])
                assert all(abs(l[-1][j]-v[n]['length'])<1e-7 for j,n in enumerate(A))
            arrays[k,key]=(np.mean(l,0),np.mean(adj,0),pred)
assert len(seen)==540
for panel in ['standard','OOD','200','400','600']:
    use=[key for i,key in enumerate(keys) if (i%24>=21 if panel=='OOD' else i%24<21 and (panel=='standard' or key.split('_')[1]==panel))]
    T=len(use)//12;draw=np.random.default_rng(601).integers(12,size=(10000,12,T))
    def ci(v):return [v.mean(),*np.percentile(v.reshape(12,T)[draw,np.arange(T)].mean((1,2)),[2.5,97.5])]
    for k in models:
        L,D,P=map(np.array,zip(*(arrays[k,key] for key in use)))
        def routed(options):
            choice=np.array(options)[P[:,options].argmin(1)]
            return D[np.arange(len(use)),choice],choice
        full,choice=routed([0,1,2])
        for a in range(3):
            subset=[j for j in range(3) if j!=a]
            two,_=routed(subset)
            row=[panel,k,A[a],gain(L.min(1),L[:,subset].min(1)).mean(),*ci(gain(full,two)),int((choice==a).sum())]
            marg.append(row)
            if panel=='standard':print('last',row)
            q=A.index(nom[A[a]]['Q']);basepair,_=routed(sorted([a,q]))
            for j in subset:
                pair,pick=routed(sorted([a,j]))
                upper=np.maximum(0,gain(L[:,j],L[:,a]));real=gain(pair,L[:,a])
                v=[panel,k,A[a],A[j],gain(L[:,j],L[:,0]).mean(),upper.mean(),*ci(real),*ci(gain(pair,basepair)),int((pick==j).sum())]
                validation.append(v)
                if panel=='standard' and k=='G4':print('val',v)
                if panel in ('standard','OOD'):
                    for i,key in enumerate(use):details.append([panel,k,key,A[a],A[j],A[pick[i]],pair[i],L[i,a],upper[i],real[i]])
table(out/'validation.csv',validation);table(out/'third_role.csv',marg);table(out/'per_map.csv',details)
save(out/'audit.json',dict(maps=len(seen),dev=252,standard=252,OOD=36,code=digest(Path(__file__)),api_calls=0,solver_calls=0))
