import sys,random,time,os,warnings,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6fa import h,b,c,g,out,read,save,table,np,digest,gain,fixed
fr=read(out/'freeze.json')
h.cfg.update(fr['configs'])
win=fr['anchors'][0]
for key,passes,rep in [('construct',0,0),('one',1,0),('three',3,0),('four',4,0),('one_repair',1,1)]:
    h.cfg[key]=dict(h.cfg[win],passes=passes,repair=rep)
h.cfg['plain']=dict(h.cfg[win],base='nearest',alternate='nearest',power=0,mismatch=0)
B=['construct','one','three','four','one_repair',win,'plain','6B_updated','G4']
C=['pair','addQ','addC']
models={k:np.array(v) for k,v in fr['model'].items()}
old={name:{k:np.array(v) for k,v in read(f).items()} for name,f in [('G4',b.hd/'G4.json'),('6B_updated',b.out/'updated.json')]}
pool=read(b.out/'freeze.json')['nominations']['quality']
def choose(x,arm):
    if arm in B[:-2]:return arm
    X=c.inputs(x,4)[None,:];S=np.array([[np.log2(len(x)/400)]])
    if arm in old:
        ids=[0,1,2] if arm=='G4' else [b.A.index(n) for n in pool]
        return b.A[int(b.pick(c.infer(4,X,S,old[arm]),ids)[0])]
    ids=[0,1]
    if arm!='pair':ids.append(fr['roles'].index(fr['nominations'][arm[-1]]))
    return fr['roles'][int(b.pick(c.infer(4,X,S,models),ids)[0])]
def trial(x,s,arm):
    t=time.perf_counter();role=choose(x,arm);cost=time.perf_counter()-t if arm not in B[:-2] else 0.
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('once');v=h.solve(role,x,s,1.25-cost)
    v.update(role=role,arm=arm,selection=cost,seed=s,warnings=[str(w.message) for w in log])
    return v
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
def verify(x,v,s,arm):
    assert v['seed']==s and v['arm']==arm and v['role']==choose(x,arm)
    assert sorted(v['route'])==list(range(len(x)))
    y=x[v['route']];l=np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()
    assert abs(l-v['length'])<1e-7 and abs(l-min(l for t,l in v['events']))<1e-7
    assert max(t for t,l in v['events'])+v['selection']<=1.250000001
def init():
    maps={f'{tag}{i:02}_{n}_{t}':g.generate(n,t,921000000+k*100000+i*1000+j*100+q) for k,(tag,count) in enumerate([('B',4),('C',6)]) for i in range(count) for j,n in enumerate([200,400,600]) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==210
    files=[Path(__file__),Path(h.__file__),Path(b.__file__),Path(c.__file__),Path(g.__file__),Path(inspect.getfile(g.coords)),out/'freeze.json',b.out/'updated.json',b.hd/'G4.json',*g.files.values()]
    plan=dict(hashes=hashes,files={str(f):digest(f) for f in files},B=B,C=C,api_calls=0,design='6F-B fixed development winner, 84 fresh maps two seeds. Four vs three passes isolates extra polish, winner vs four isolates relocation. Plain nearest with same repair vs winner. 6F-C 126 other maps 3 seeds. Require addC better than addQ and pair with both 95% lower bounds positive and positive in all three solver seed groups. Freeze G4-style model. Weighted C and C nominate same candidate, share one trial. No retraining. Equal 1.25s including selection.')
    if not (out/'protocol.json').exists():
        for folder in [b.out,h.out,c.dest,c.g,g.dev,b.hd,g.old.OUT.with_name('20261215_TSP400_阶段5D独立分工'),g.old.OUT,g.old.previous.OUT,g.old.prior.OUT]:
            with np.load(folder/'cases.npz') as arch:assert not set(hashes.values()).intersection(g.p.base.fingerprint(arch[a]) for a in arch.files)
        np.savez(out/'cases.npz',**maps)
    fixed(out/'protocol.json',plan)
    assert fr['nominations']['C']==fr['nominations']['weighted']!=fr['nominations']['Q']
    return maps
def report(tag,z):
    arms=B if tag=='B' else C
    pairs=[('one','construct'),('three','one'),('four','three'),(win,'four'),(win,'one_repair'),(win,'plain'),(win,'6B_updated'),(win,'G4')] if tag=='B' else [('addC','addQ'),('addC','pair'),('addQ','pair')]
    nr=len(z)//21;ix=np.random.default_rng(6161216).integers(nr,size=(10000,nr,21))
    result=[];lines=['# 6F-'+tag+' 独立验证','','正数表示左侧方案的路线更短。每图先合并种子，再平均逐图百分比。区间按规模和分布分层重采样一万次。','','|方案|对照|平均缩短 %|95% 区间 %|各求解种子 %|','|---|---|---:|---:|---|']
    for l,r in pairs:
        a=z[:,:,arms.index(l)];b0=z[:,:,arms.index(r)]
        d=gain(a.mean(1),b0.mean(1));seeds=gain(a,b0).mean(0)
        lo,hi=np.percentile(d.reshape(nr,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
        result.append(dict(left=l,right=r,gain=d.mean(),low=lo,high=hi,seeds=seeds.tolist(),supported=bool(lo>0 and seeds.min()>0)))
        lines.append(f'|{l}|{r}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|'+', '.join(f'{a:.4f}' for a in seeds)+'|')
    if tag=='C':lines.extend(['','互补提名同时胜过质量提名和原双角色池的检验'+('通过' if all(a['supported'] for a in result[:2]) else '未通过')+'。加权互补与普通互补选出同一候选，不能比较两种指标的高低。'])
    save(out/f'{tag}_summary.json',result)
    (out/f'6F-{tag}实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    return result
def main():
    check();maps=init()
    for tag,arms,seeds in [('B',B,2),('C',C,3)]:
        folder=out/tag;folder.mkdir(exist_ok=True)
        part=[k for k in maps if k.startswith(tag)]
        z=np.empty((len(part),seeds,len(arms)))
        rows=[['map','seed','arm','role','length','selection','elapsed','warnings']]
        for i,k in enumerate(part):
            x=maps[k]
            for j in range(seeds):
                s=951000000+(tag=='C')*10000000+20000*(i*seeds+j)
                order=arms.copy();random.Random(616+i).shuffle(order)
                if tag=='B' and j:order.reverse()
                if tag=='C':order=order[j:]+order[:j]
                for a in order:
                    check();file=folder/f'{k}_{j}_{a}.json'
                    v=read(file) if file.exists() else trial(x,s,a)
                    verify(x,v,s,a)
                    if not file.exists():check();save(file,v)
                    z[i,j,arms.index(a)]=v['length']
                    rows.append([k,s,a,v['role'],v['length'],v['selection'],v['elapsed'],len(v['warnings'])])
                save(out/'state.json',dict(stage='6F-'+tag,status='running',pid=os.getpid(),completed=len(rows)-1,total=z.size,updated=time.strftime('%F %T')))
                print(time.strftime('%T'),tag,len(rows)-1,k,flush=True)
        table(out/f'{tag}_per_seed.csv',rows);result=report(tag,z)
    save(out/'state.json',dict(status='completed',runs=2646,primary=all(a['supported'] for a in result[:2])))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(out/'state.json',dict(status='paused' if isinstance(e,InterruptedError) else 'error',reason=str(e),runs=len(list(out.glob('?/*.json')))))
        raise
