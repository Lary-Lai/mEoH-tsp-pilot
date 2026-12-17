import sys,time,random,warnings,os,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage6fbc as f
from stage6fbc import h,b,c,g,np,fr,models,read,save,table,fixed,digest,gain
out=c.base/'20261216_阶段6G角色互补上限与分工复验'
out.mkdir(exist_ok=True)
roles=fr['roles']
def state(status,**kw):
    save(out/'state.json',dict(status=status,updated=time.strftime('%F %T'),pid=os.getpid(),**kw))
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('pause')
def init():
    maps={f'{tag}{i:02}_{n}_{t}':g.generate(n,t,941000000+k*100000+i*1000+j*100+q) for k,(tag,count) in enumerate([('A',4),('B',6)]) for i in range(count) for j,n in enumerate([200,400,600]) for q,t in enumerate(g.labels)}
    hashes={k:g.p.base.fingerprint(x) for k,x in maps.items()}
    assert len(set(hashes.values()))==210
    files=[Path(__file__),Path(f.__file__),Path(h.__file__),Path(b.__file__),Path(c.__file__),Path(g.__file__),Path(inspect.getfile(g.coords)),f.out/'freeze.json',*g.files.values()]
    plan=dict(roles=roles,hashes=hashes,files={str(p):digest(p) for p in files},budget=1.25,api_calls=0,design='A: 84 maps 3 seeds. Four full trajectories. Replay frozen 6F addQ, pair and all4 with measured selection time deducted. Map oracle uses mean across seeds. Leave-one-seed-out tests portability. B: 126 independent maps. Train once on A: smallest mean relative length per size and predicted type, fallback to size. Compare with A best fixed single and 6F addQ. Size only, known type and all4 secondary. Proceed to C objective design if A leave-one-out beats addQ with positive lower bound and B auto beats both by >=0.1 percent with positive stratified bootstrap lower bounds and all 3 seed means positive. No online generation.')
    if not (out/'protocol.json').exists():
        for folder in [f.out,b.out,h.out,c.dest,c.g,g.dev,b.hd,g.old.OUT.with_name('20261215_TSP400_阶段5D独立分工'),g.old.OUT,g.old.previous.OUT,g.old.prior.OUT]:
            with np.load(folder/'cases.npz') as ar:assert not set(hashes.values()).intersection(g.p.base.fingerprint(ar[a]) for a in ar.files)
        np.savez(out/'cases.npz',**maps)
    fixed(out/'protocol.json',plan)
    return maps
def run(tag,maps,rule=None):
    folder=out/tag;folder.mkdir(exist_ok=True)
    data=[(k,x) for k,x in maps.items() if k.startswith(tag)]
    rows=[['map','seed','role','length','elapsed','warnings']]
    routes=[['map','policy','choice','selection_s','seed0','seed1','seed2']]
    allz=[];values={};features=[]
    for i,(k,x) in enumerate(data):
        check()
        m=len(x);label=k.split('_',2)[2]
        fn=folder/(k+'_choice.json')
        if not fn.exists():
            picks={}
            for name,ids in [('pair',[0,1]),('addQ',[0,1,2]),('all4',[0,1,2,3])]:
                t=time.perf_counter();X=c.inputs(x,4);pred=c.infer(4,X[None,:],np.array([[np.log2(m/400)]]),models)
                a=int(b.pick(pred,ids)[0]);picks[name]=[a,time.perf_counter()-t]
            typ=str(m)+'_'+str(int(X[:7].argmax()))
            if rule:
                t=time.perf_counter();key=str(len(x))+'_'+str(int(c.inputs(x,4)[:7].argmax()))
                a=rule['auto'].get(key,rule['size'][str(len(x))]);picks['auto']=[a,time.perf_counter()-t]
                picks['size']=[rule['size'][str(m)],0.]
                picks['known']=[rule['known'][str(m)+'_'+label],0.]
                picks['fixed']=[rule['fixed'],0.]
            save(fn,dict(picks=picks,typ=typ))
        meta=read(fn);features.append([str(m),meta['typ'],str(m)+'_'+label])
        z=np.empty((3,4));res={}
        order=list(range(4));random.Random(6616+i).shuffle(order)
        for j in range(3):
            s=1010000000+int(tag=='B')*20000000+(i*3+j)*30000
            for a in order[j:]+order[:j]:
                check();file=folder/f'{k}_{j}_{a}.json'
                if file.exists():v=read(file)
                else:
                    with warnings.catch_warnings(record=True) as log:
                        warnings.simplefilter('once');v=h.solve(roles[a],x,s,1.25)
                    v.update(seed=s,key=k,role=roles[a],warnings=[str(w.message) for w in log])
                assert (v['seed'],v['key'],v['role'])==(s,k,roles[a])
                assert sorted(v['route'])==list(range(m))
                y=x[v['route']];assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
                assert max(t for t,l in v['events'])<=1.25 and abs(min(l for t,l in v['events'])-v['length'])<1e-7
                if not file.exists():check();save(file,v)
                z[j,a]=v['length'];res[j,a]=v['events']
                rows.append([k,s,roles[a],v['length'],v['elapsed'],len(v['warnings'])])
            state('running',stage=tag,completed=len(rows)-1,total=len(data)*12,map=k)
        allz.append(z)
        for name,(a,cost) in meta['picks'].items():
            ls=[min(l for t,l in res[j,a] if t+cost<=1.25) for j in range(3)]
            values.setdefault(name,[]).append(ls);routes.append([k,name,roles[a],cost,*ls])
        print(time.strftime('%T'),tag,i+1,k,flush=True)
    table(out/f'{tag}_solves.csv',rows);table(out/f'{tag}_replay.csv',routes)
    z=np.array(allz);ix=np.arange(len(z));mean=z.mean(1);loss=100*(mean/mean.min(1,keepdims=True)-1)
    best=int(loss.mean(0).argmin())
    if tag=='A':
        rule={'fixed':best}
        for j,key in enumerate(['size','auto','known']):
            col=np.array(features)[:,j];rule[key]={v:int(loss[col==v].mean(0).argmin()) for v in sorted(set(col))}
        fixed(out/'frozen_B.json',rule);values['fixed']=z[:,:,best]
    values['oracle']=z[ix,:,mean.argmin(1)]
    values['heldout']=np.stack([z[ix,j,np.delete(z,j,axis=1).mean(1).argmin(1)] for j in range(3)],axis=1)
    for a in range(4):values['R'+str(a)]=z[:,:,a]
    nr=len(z)//21;idx=np.random.default_rng(61617).integers(nr,size=(10000,nr,21))
    results={};lines=['# 6G-'+tag+' 角色互补验证','','正数表示路线缩短。每图先合并三个种子，再对地图等权平均。区间按规模和分布分层重采样。oracle 为逐图事后最佳，heldout 用另两个种子选角色，均不用于实际部署。','','|策略|参照|平均改善 %|95% 区间|200 / 400 / 600 改善 %|','|---|---|---:|---|---|']
    for name,v in values.items():
        for ref in ['addQ','fixed']:
            if name==ref:continue
            r=np.array(values[ref]);d=gain(np.mean(v,1),r.mean(1));seeds=gain(v,r).mean(0)
            lo,hi=np.percentile(d.reshape(nr,21)[idx,np.arange(21)].mean((1,2)),[2.5,97.5])
            sc=d.reshape(nr,3,7).mean((0,2))
            results[name+'_'+ref]=dict(avg=d.mean(),low=lo,high=hi,seeds=seeds.tolist(),scales=sc.tolist(),passed=bool(lo>0 and d.mean()>=.1 and seeds.min()>0))
            lines.append(f'|{name}|{ref}|{d.mean():.4f}|[{lo:.4f}, {hi:.4f}]|'+', '.join(f'{v:.4f}' for v in sc)+'|')
    save(out/f'{tag}_summary.json',results)
    (out/f'6G-{tag}实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    return results,rule
def main():
    check();maps=init()
    a,rule=run('A',maps)
    bres,_=run('B',maps,rule)
    ok=bool(a['heldout_addQ']['low']>0 and all(bres['auto_'+r]['passed'] for r in ['fixed','addQ']))
    if ok:
        (out/'6G-C目标设计.md').write_text('固定三轮精修和移位修复。仅在 A 开发图上搜索。目标一最小化逐图相对冻结单算法的平均路线增幅。目标二最大化加入候选后，在原组合相对四角色逐图最佳落后最多的四分之一开发图上的交叉验证路线缩短比例。薄弱图集在搜索前冻结。质量单目标、Pareto、MEoH 共用初始池、预算和种子。冻结提名后另用新图复验，B 不参与训练或确认。',encoding='utf8')
    state('completed',runs=2520,gate=ok)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        state('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
