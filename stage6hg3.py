import sys,csv,collections,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage6hg2 as m
from stage6hg2 import np,read,save,table,digest,gain,roles,old
out=m.out.parent/'20261216_阶段6HG3联合分析与冻结';out.mkdir(exist_ok=True)
spec=[('C8',m.c.out,'C8',84),('E',m.d.out,'E',42),('F',m.d.out,'F',84),('G2C',m.out,'C',42)]
labels=m.g.labels;arms=['fixed','addQ','C8'];files={};seen=set();seeds=set();data=[];walls=[];warn=[];meta=[];winners=[];rawhash=hashlib.sha256()
save(out/'plan.json',dict(api=0,script=digest(Path(__file__)),design='Retrospective paired map-level analysis. Weight maps equally, stratify bootstrap by batch, size, distribution 20000 repeats. Reference freeze if both lower bounds positive, all batch means positive, >=95% complete and removing any one batch leaves means positive. Original 0.10% dual threshold reported separately.'))
for tag,folder,t,count in spec:
    plan=read(folder/'protocol.json')
    for path,h in plan['files'].items():assert digest(Path(path))==h
    files.update(plan['files'])
    for name in ['protocol.json',t+'.csv','cases.npz']:files[str(folder/name)]=digest(folder/name)
    rr=list(csv.DictReader((folder/(t+'.csv')).open(encoding='utf-8-sig')))
    rec=collections.defaultdict(dict)
    for v in rr:
        a='C8' if v['arm']=='final' else v['arm']
        if a not in arms:continue
        key=(int(v['seed']),a);assert key not in rec[v['map']];rec[v['map']][key]=v
    assert len(rec)==count
    with np.load(folder/'cases.npz') as ar:
        for k in sorted(rec):
            x=ar[k];fp=m.g.p.base.fingerprint(x);assert fp==plan['hashes'][k] and fp not in seen;seen.add(fp)
            _,n,dist=k.split('_',2);assert len(x)==int(n)
            ss=sorted(set(s for s,a in rec[k]));assert len(ss)==3 and not seeds.intersection(ss);seeds.update(ss)
            lengths=[];wall=[];hit=[];warning=0
            for j,s in enumerate(ss):
                l=[];w=[]
                for a in arms:
                    row=rec[k][s,a];code=row['arm'];p=folder/t/f'{k}_{j}_{code}.json';rawhash.update(p.read_bytes());v=read(p)
                    assert v['key']==k and v['seed']==s and float(row['length'])==v['length'] and row['complete']=='True'
                    m.r.verify(v,x,s,code)
                    assert float(row.get('wall',row.get('elapsed')))==v['elapsed']
                    if a=='fixed':assert v['winner']==0
                    if a=='C8':
                        assert sorted(q['a'] for q in v['trials'])==list(map(int,old[n][0])) and all(q['length'] is not None for q in v['trials'])
                        hit.append(v['winner'])
                    warning+=len(v['warnings']);l.append(v['length']);w.append(v['elapsed']*1000)
                lengths.append(l);wall.append(w)
            meta.append([tag,k,int(n),dist,fp]);data.append(lengths);walls.append(wall);warn.append(warning);winners.append(hit)
    print(tag,len(seen),flush=True)
z=np.array(data);wall=np.array(walls);assert z.shape==(252,3,3)
means=z.mean(1);D=gain(means[:,2,None],means[:,:2]);S=gain(z[:,:,2,None],z[:,:,:2])
batch,key,size,dist,fp=np.array(meta).T
table(out/'maps.csv',[['batch','map','size','distribution','sha256','warnings',*arms,'gain_fixed_pct','gain_addQ_pct','role1','role2','role3']]+[meta[i]+[warn[i],*means[i],*D[i],*winners[i]] for i in range(252)])
rng=np.random.default_rng(6203);samples=np.zeros((20000,2));groups={}
for tag,folder,t,count in spec:
    for n in ['200','400','600']:
        for a in labels:
            ids=np.where((batch==tag)&(size==n)&(dist==a))[0];assert len(ids)==count//21
            groups[tag,n,a]=(ids,D[rng.choice(ids,(20000,len(ids)))].sum(1))
def calc(mask):
    d=D[mask];draw=sum(v for ids,v in groups.values() if mask[ids[0]])/len(d)
    lo,hi=np.percentile(draw,[2.5,97.5],axis=0)
    return [len(d),*d.mean(0),lo[0],hi[0],lo[1],hi[1]]
allm=np.ones(252,bool);results={'all':calc(allm)}
for col in [batch,size,dist]:
    for v in sorted(set(col)):results[v]=calc(col==v)
for tag,*_ in spec:results['without_'+tag]=calc(batch!=tag)
table(out/'subgroups.csv',[['group','maps','fixed','addQ','fixed_lower','fixed_upper','addQ_lower','addQ_upper']]+[[k,*v] for k,v in results.items()])
tot=results['all'];sensitivity={}
for j,a in enumerate(arms[:2]):
    x=D[:,j];y=np.sort(x)
    sensitivity[a]=dict(win=int(sum(x>0)),tie=int(sum(x==0)),loss=int(sum(x<0)),median=np.median(x),trim5=y[13:-13].mean(),remove_top5=y[:-5].mean(),remove_top13=y[:-13].mean(),no_warning=x[np.array(warn)==0].mean(),seeds=S[:,:,j].mean(0).tolist(),equal_batch=np.mean([results[tag][1+j] for tag,*_ in spec]))
supported=bool(min(tot[3],tot[5])>0 and all(min(results[t][1:3])>0 and min(results['without_'+t][1:3])>0 for t,*_ in spec))
gate=bool(supported and min(tot[1:3])>=.1 and S.mean((0,1)).min()>0)
timing={a:[wall[:,:,i].mean(),np.percentile(wall[:,:,i],95)] for i,a in enumerate(arms)}
save(out/'audit.json',dict(inputs=files,raw_sha256=rawhash.hexdigest(),maps=len(seen),runs=z.size,warnings=sum(warn),sensitivity=sensitivity,timing=timing,freeze=supported,gate=gate))
print(results,sensitivity,timing,supported,gate,sum(warn))
