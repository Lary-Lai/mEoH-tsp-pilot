import sys,random,warnings,os,time,inspect
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import stage5hc as c
import stage5g as g
from stage5f_router import read,save,digest,table,np,csv
out=c.base/'20261215_阶段5H-D冻结独立复验'
out.mkdir(exist_ok=True)
raw=out/'raw';raw.mkdir(exist_ok=True)
arms=c.arms+['G0','G3','G4']
def freeze():
    nom=read(c.out/'nomination.json');prot=read(c.out/'protocol.json')
    assert nom['policy']=='G4' and digest(c.out/'protocol.json')==nom['protocol']
    assert digest(c.hb/'features.csv')==prot['input'] and digest(here/'stage5hc.py')==prot['code']
    assert digest(c.dest/'model.json')==nom['base_model']
    data=list(csv.DictReader((c.hb/'features.csv').open(encoding='utf-8-sig')))
    tr=[r for r in data if r['panel']!='C400']
    assert len(tr)==252
    with np.load(c.dest/'cases.npz') as f,np.load(c.g/'cases.npz') as h:
        X=[(f if r['panel']=='F400' else h)[r['map']] for r in tr]
        L=np.array([[float(r[n]) for n in c.arms] for r in tr])
        y=100*(L/L.mean(1,keepdims=True)-1)
        s=np.log2(np.array([len(x) for x in X])[:,None]/400)
        models={0:{},4:{k:np.array(v) for k,v in nom['model'].items()}}
        for k in (3,4):
            b=c.fit(k,np.array([c.inputs(x,k) for x in X]),s,y)
            if k==4:assert all(np.allclose(v,models[4][n],atol=1e-10,rtol=1e-10) for n,v in b.items())
            else:models[k]=b
        test=[r for r in csv.DictReader((c.out/'predictions.csv').open(encoding='utf-8-sig')) if r['test']=='novel']
        assert len(test)==36
        for r in test:
            for k in models:assert c.arms[c.route(h[r['map']],k,models[k])]==r[f'G{k}']
    for k,v in models.items():
        file=out/f'G{k}.json'
        content=c.m if k==0 else {a:b.tolist() for a,b in v.items()}
        if file.exists():assert read(file)==content
        else:save(file,content)
    print('G4 parameters verified, G3 rebuilt, 108 historical predictions matched',flush=True)
def init():
    if not (out/'protocol.json').exists():freeze()
    assert read(out/'G0.json')==c.m
    for k in [3,4]:models[k]={a:np.array(b) for a,b in read(out/f'G{k}.json').items()}
    plan=dict(files={str(v):digest(v) for v in [Path(__file__),here/'stage5hc.py',here/'stage5g.py',Path(inspect.getfile(g.coords)),*g.files.values(),c.out/'nomination.json',*[out/f'G{k}.json' for k in models]]},
        arms=arms,api_calls=0,cap=1.25,groups=864,design='252 standard maps. Primary: average per-map percent shortening of mean length across 3 seeds. G4 must beat G0, radius, split, bridge with all lower 95% paired map stratified bootstrap bounds >0. Report pooled sensitivity and individual sizes. Separate secondary test G3 vs G0 on 36 fresh maps of 3 previously studied OOD families. No model updates. Count selector time. Score best completed route by deadline, log overshoot.')
    maps={}
    for i in range(12):
        for j,(n,types) in enumerate([(200,g.labels),(400,g.labels),(600,g.labels),(400,g.panels['C400'][1])]):
            for t,typ in enumerate(types):
                key=f'HD{i:02}_{n}_{typ}'
                maps[key]=g.generate(n,typ,351000000+i*1000+j*100+t)
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==len(maps)==288
    plan['maps']=hashes
    if (out/'protocol.json').exists():
        assert read(out/'protocol.json')==plan
        with np.load(out/'cases.npz') as f:assert all(np.array_equal(f[k],x) for k,x in maps.items())
    else:
        for folder in [c.dest,c.g,g.dev,g.old.OUT.with_name('20261215_TSP400_阶段5D独立分工'),g.old.OUT,g.old.previous.OUT,g.old.prior.OUT]:
            with np.load(folder/'cases.npz') as f:assert not set(hashes.values()).intersection(g.p.base.fingerprint(f[k]) for k in f.files)
        np.savez(out/'cases.npz',**maps);save(out/'protocol.json',plan)
    return maps
models={0:{}}
def choose(x,n):
    if n in c.arms:return n
    k=int(n[1]);return c.arms[c.route(x,k,models[k])]
def trial(x,n,s):
    start=time.perf_counter()
    role=choose(x,n)
    seconds=time.perf_counter()-start if n not in c.arms else 0.
    try:
        g.cap=1.25-seconds
        v=g.run(role,x,s,0)
    finally:g.cap=1.25
    return dict(**v,choice=role,selection=seconds,total=time.perf_counter()-start)
def verify(b,key,s,x):
    assert b['map']==key and b['seed']==s and set(b['data'])==set(arms)
    for n,v in b['data'].items():
        assert choose(x,n)==v['choice'] and sorted(v['route'])==list(range(len(x)))
        y=x[v['route']]
        assert abs(np.linalg.norm(y-np.roll(y,1,axis=0),axis=1).sum()-v['length'])<1e-7
        assert abs(min(l for t,l in v['events'])-v['length'])<1e-7
        assert max(t for t,l in v['events'])+v['selection']<=1.25+1e-10
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('STOP or AC disconnected')
def analyze(z,rows,latency):
    assert z.shape==(12,24,3,6) and np.isfinite(z).all() and (z>0).all()
    result={};lines=['# 5H-D 冻结独立复验','','每图先合并三个求解种子，再平均每张地图的路线缩短比例。按规模和分布分层，配对重采样一万次。正数表示路线缩短。每组预算 1.25 秒，计入选择开销。截止后完成的路线不计分。','']
    for tag,sl in [('standard',slice(0,21)),('TSP200',slice(0,7)),('TSP400',slice(7,14)),('TSP600',slice(14,21)),('OOD',slice(21,24))]:
        a=z[:,sl].mean(2);n=a.shape[1]
        draws=np.random.default_rng(571518).integers(12,size=(10000,12,n));stats={}
        for k in [5,4]:
            for j in range(6):
                if j==k:continue
                d=100*(1-a[:,:,k]/a[:,:,j])
                ci=np.percentile(d[draws,np.arange(n)].mean((1,2)),[2.5,97.5])
                stats[arms[k]+' vs '+arms[j]]=[d.mean(),*ci,100*(1-a[:,:,k].mean()/a[:,:,j].mean())]
        result[tag]=stats
        lines.extend(['## '+tag,'','|比较|平均缩短 %|95% 区间 %|按总长度缩短 %|','|---|---:|---:|---:|'])
        for label,v in stats.items():lines.append(f'|{label}|{v[0]:.4f}|[{v[1]:.4f}, {v[2]:.4f}]|{v[3]:.4f}|')
        lines.append('')
    result['primary']=all(result['standard']['G4 vs '+n][1]>0 for n in arms[:4])
    result['secondary']=bool(result['OOD']['G3 vs G0'][1]>0)
    result['median_ms']={n:float(np.median(latency[n])*1000) for n in arms}
    result['warning_runs']=sum(bool(r[-1]) for r in rows[1:])
    lines[2:2]=['常规图 G4 同时超过 G0 及三个固定算法的主检验'+('通过' if result['primary'] else '未通过')+'。陌生图 G3 相对 G0 的次检验'+('通过' if result['secondary'] else '未通过')+'。其余对照为探索性分析。陌生图来自开发时曾分析过的网格、螺旋、混合三类分布，本次实例全新。','']
    return result,lines
def main():
    maps=init();check()
    for n in arms:trial(g.generate(400,'uniform',359000000),n,361000000)
    z=np.full((12,24,3,6),np.nan);latency={n:[] for n in arms}
    rows=[['map','size','family','group','seed','arm','choice','length','selection','elapsed','total','warnings']]
    for i,(key,x) in enumerate(maps.items()):
        base=arms.copy();random.Random(571519+i%24).shuffle(base)
        for j in range(3):
            check();q=i*3+j;seed=371000000+q*10000
            f=raw/f'{key}_{j}.json'
            if not f.exists():
                data={};rot=(i//24+j)%6
                for n in base[rot:]+base[:rot]:
                    check()
                    with warnings.catch_warnings(record=True) as log:
                        warnings.simplefilter('once')
                        data[n]=trial(x,n,seed)
                        data[n]['warnings']=[str(w.message) for w in log]
                check();b=dict(map=key,seed=seed,data=data)
                verify(b,key,seed,x);save(f,b)
            b=read(f);verify(b,key,seed,x)
            for h,n in enumerate(arms):
                v=b['data'][n];z[i//24,i%24,j,h]=v['length'];latency[n].append(v['selection'])
                rows.append([key,len(x),key.split('_',2)[2],j,seed,n,v['choice'],v['length'],v['selection'],v['elapsed'],v['total'],len(v['warnings'])])
            save(out/'state.json',dict(status='running',pid=os.getpid(),completed=q+1,total=864,updated=time.strftime('%F %T')))
            print(time.strftime('%T'),q+1,key,flush=True)
    result,lines=analyze(z,rows,latency)
    table(out/'per_seed.csv',rows);save(out/'summary.json',result)
    (out/'阶段5H-D实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    save(out/'state.json',dict(status='completed',completed=864,total=864,primary=result['primary'],secondary=result['secondary']))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(out/'state.json',dict(status='paused' if isinstance(e,InterruptedError) else 'error',completed=len(list(raw.glob('*.json'))),total=864,reason=str(e)))
        raise
