import sys,os,ast,time,random,warnings,collections,inspect
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from stage5g_weights import assess,out as folder
from stage5f_router import dest,dev,ep,read,save,digest,table,features,predict,labels
from scipy.spatial.distance import cdist
from scipy.cluster.vq import kmeans2
from scipy.cluster.hierarchy import linkage,fcluster
import c_tsp400_density_roles as old
from run_stage3d import coords
p,np=old.p,old.np
p.torch.set_num_threads(1)
fp=read(dest/'protocol.json')
files={'stage5c':here/'c_tsp400_stage5c_plus.py','stage5d':here/'c_tsp400_stage5d.py','router':here/'stage5f_router.py','model':dest/'model.json','code':here/'c_tsp400_stage5f.py'}
assert all(digest(v)==fp[k] for k,v in files.items())
# Preserve solver logic. Replace the hard-coded problem dimension only.
def extract(path,funcs,dims):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in funcs]
    assert len(tree.body)==len(funcs)
    for f in tree.body:
        if f.name in dims:
            f.body.insert(0,ast.parse('N='+dims[f.name]).body[0])
            class Resize(ast.NodeTransformer):
                def visit_Constant(self,node):
                    return ast.Name(id='N',ctx=ast.Load()) if node.value==400 else node
            Resize().visit(f)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),globals())
extract(files['stage5c'],['greedy','build','polish'],dict(greedy='len(w)',build='len(x)',polish='len(r)'))
extract(files['stage5d'],['bridge','run'],dict(run='len(x)'))
names=['density','radius','split','bridge']
m=read(files['model']);model=np.array(m['centers']),np.array(m['scale'])
cap=fp['cap']
assert cap==1.25 and labels==m['labels']
panels={'B200':(200,labels),'B600':(600,labels),'C400':(400,['jittered_grid','spiral','mixed']),'D400':(400,labels)}
def generate(n,t,s):
    rng=np.random.default_rng(s)
    if t=='separated':
        centers=np.array([[.17,.17],[.83,.17],[.5,.82],[.5,.45],[.15,.8]])[:rng.integers(3,6)]
        return np.clip(centers[rng.integers(len(centers),size=n)]+rng.normal(0,.035,(n,2)),0,1)
    if t=='spiral':
        a=rng.uniform(0,4*np.pi,n);u=a+rng.uniform(0,2*np.pi)
        return np.clip(.5+(.045+.032*a[:,None])*np.c_[np.cos(u),np.sin(u)]+rng.normal(0,.01,(n,2)),0,1)
    if t=='mixed':
        return np.vstack([coords(n//2,'uniform',s),coords(n-n//2,'cluster3',s+500000)])
    return coords(n,t,s)
def choose(x,exclude=None):
    f=features(x)
    if exclude is None:j=predict(f,model)
    else:
        distance=np.sum(((model[0]-f)/model[1])**2,axis=1)
        distance[np.array(m['roles'])==exclude]=np.inf
        j=int(distance.argmin())
    return m['roles'][j],labels[j]
def trial(n,x,s):
    global cap
    budget=cap
    t=time.perf_counter()
    if n=='auto':role,pred=choose(x)
    elif n.startswith('drop_'):role,pred=choose(x,n[5:])
    else:role,pred=n,None
    cost=time.perf_counter()-t if pred else 0.
    try:
        cap=budget-cost
        a=run(role,x,s,0)
    finally:cap=budget
    return dict(**a,choice=role,prediction=pred,selection=cost)
def check():
    if (folder/'STOP').exists() or p.segmented.power_status()['ac_line']!=1:raise InterruptedError('STOP or AC disconnected')
def validate(row,key,s,x,arms):
    assert row['key']==key and row['seed']==s and set(row['data'])==set(arms)
    for n,a in row['data'].items():
        assert sorted(a['route'])==list(range(len(x)))
        y=x[a['route']]
        assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-a['length'])<1e-7
        assert all(t+a['selection']<=cap+1e-10 for t,l in a['events'])
        assert abs(a['length']-min(l for t,l in a['events']))<1e-9
        if n=='auto' or n.startswith('drop_'):assert choose(x,n[5:] or None)==(a['choice'],a['prediction'])
        else:assert a['choice']==n
def init():
    maps={}
    for j,(tag,(n,types)) in enumerate(panels.items()):
        for i in range(12):
            for k,t in enumerate(types):
                maps[f'{tag}_{i:02}_{t}']=generate(n,t,174000000+j*10000+i*100+k)
    hashes={k:p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==len(maps)==288
    for folder0 in [dest,dev,old.OUT.with_name('20261215_TSP400_阶段5D独立分工'),old.OUT,old.previous.OUT,old.prior.OUT]:
        with np.load(folder0/'cases.npz') as f:assert not set(hashes.values()).intersection(p.base.fingerprint(f[k]) for k in f.files)
    plan=dict(code=digest(Path(__file__)),coords=digest(Path(inspect.getfile(coords))),analysis=digest(here/'stage5g_weights.py'),sources={k:digest(v) for k,v in files.items()},hashes=hashes,cap=cap,api_calls=0,
     design='12 maps per distribution, 3 matched solver seeds. Deduct selection from deadline. No retraining. B200 and B600 separately require positive paired stratified 95% bootstrap lower gain against each fixed solver and >=2 roles. C400 same criterion on pooled novel families. D400 compare full to nearest eligible centroid after excluding one role, per role Bonferroni 98.3333% intervals. No joint generalization claim across panels.')
    if (folder/'protocol.json').exists():
        assert read(folder/'protocol.json')==plan
        with np.load(folder/'cases.npz') as f:assert all(np.array_equal(f[k],x) for k,x in maps.items())
    else:
        np.savez(folder/'cases.npz',**maps);save(folder/'protocol.json',plan)
    return maps
def analyze(tag,types,arms,rows,z,choices,warn):
    x=z.mean(2)
    k,v=assess(x,np.ones(len(types)))
    if tag=='D400':
        draw=np.random.default_rng(51716).integers(12,size=(10000,12,len(types)))
        boot=x[draw,np.arange(len(types))].mean((1,2))
        v[:,1:]=np.percentile(100*(1-boot[:,[-1]]/boot[:,:-1]),[2.5/3,100-2.5/3],axis=0).T
    stats=dict(arms=arms,types=types,means=x.mean(0).tolist(),gains=v.tolist(),choices=dict(choices),warning_runs=warn,positive_lower=[arms[j] for j in range(3) if v[j,1]>0])
    if tag!='D400':stats.update(passed=bool(np.all(v[:,1]>0) and len(choices)>=2),best=arms[k])
    save(folder/tag/'summary.json',stats)
    table(folder/tag/'per_seed.csv',rows)
    return stats
def report(results):
    lines=['# 阶段 5G 路由泛化与角色消融','','模型沿用 5F，单次预算 1.25 秒，包含自动选法时间。每类 12 张新图，每图 3 个配对种子。先按图合并种子，再分层配对重采样 10000 次。正值表示完整路由缩短路线。B、C 分面板用 95% 区间，D 三项消融使用 Bonferroni 校正的 98.33% 区间。','']
    for tag,r in results.items():
        lines+=['## '+tag,'',('通过' if r.get('passed') else '未通过') if tag!='D400' else '移除一个角色后，在剩余角色中选择距离最近的类别中心。','',f"自动组各角色使用图数 {r['choices']}，含警告的运行数 {r['warning_runs']}。",'']
        for n,v in zip(r['arms'],r['gains']):lines.append('相对 '+n+' 缩短 %.4f%%，区间 [%.4f%%, %.4f%%]。'%tuple(v))
        lines+=['','|地图|'+'|'.join(r['arms'])+'|','|---|---:|---:|---:|---:|']
        for t,v in zip(r['types'],r['means']):lines.append('|'+t+'|'+'|'.join(f'{l:.5f}' for l in v)+'|')
        lines+=['']
    (folder/'5G-BCD.md').write_text('\n'.join(lines),encoding='utf8')
def main():
    check();maps=init()
    done=0;results={}
    for panel,(tag,(n,types)) in enumerate(panels.items()):
        arms=['drop_radius','drop_split','drop_bridge','auto'] if tag=='D400' else fp['arms']
        sub=folder/tag;sub.mkdir(exist_ok=True)
        rows=[['map','type','group','seed','arm','choice','prediction','length','selection_seconds','solver_elapsed','warnings']]
        z=np.empty((12,len(types),3,4));choices=collections.Counter();warn=0
        if not (sub/'summary.json').exists():
            for name in names[1:]:trial(name,generate(n,'uniform',191000000+panel),192000000)
        for i in range(12):
            for j,t in enumerate(types):
                key=f'{tag}_{i:02}_{t}';x=maps[key]
                order=arms.copy();random.Random(35411+j+panel*30).shuffle(order)
                for g in range(3):
                    check();file=sub/f'{key}_{g}.json'
                    s=200000000+done*10000
                    if not file.exists():
                        data={};rot=(i+g)%4
                        for name in order[rot:]+order[:rot]:
                            check()
                            with warnings.catch_warnings(record=True) as log:
                                warnings.simplefilter('once')
                                data[name]=trial(name,x,s)
                                data[name]['warnings']=[str(w.message) for w in log]
                        check();row=dict(key=key,seed=s,data=data)
                        validate(row,key,s,x,arms);save(file,row)
                    row=read(file);validate(row,key,s,x,arms)
                    for h,name in enumerate(arms):
                        a=row['data'][name];warn+=bool(a['warnings'])
                        z[i,j,g,h]=a['length']
                        rows.append([key,t,g,s,name,a['choice'],a['prediction'],a['length'],a['selection'],a['elapsed'],len(a['warnings'])])
                    if not g:choices[row['data']['auto']['choice']]+=1
                    done+=1
                    save(folder/'state.json',dict(status='running',panel=tag,completed=done,total=864,pid=os.getpid(),updated=time.strftime('%F %T')))
                    print(time.strftime('%T'),done,key,flush=True)
        results[tag]=analyze(tag,types,arms,rows,z,choices,warn);report(results)
    save(folder/'summary.json',results)
    save(folder/'state.json',dict(status='completed',completed=done,total=864))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(folder/'state.json',dict(status='paused' if isinstance(e,InterruptedError) else 'error',completed=len(list(folder.glob('*/*_?.json'))),total=864,reason=str(e)))
        raise


