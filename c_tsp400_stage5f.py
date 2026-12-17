import sys,os,time,random,warnings,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from stage5f_router import dest,dev,ep,labels,read,save,digest,table,features,predict
d=here/'c_tsp400_stage5d.py'
assert digest(d)==ep['stage5d'] and digest(here/'c_tsp400_stage5c_plus.py')==ep['stage5c']
exec(compile(d.read_text(encoding='utf-8-sig').split('solve,aco=')[0],str(d),'exec'))
out=dest
p.torch.set_num_threads(1)
arms=names[1:]+['auto']
m=read(out/'model.json')
assert types==labels==m['labels'] and cap==1.25
model=np.array(m['centers']),np.array(m['scale'])
def select(x):
    j=predict(features(x),model)
    return m['roles'][j],m['labels'][j]
def trial(n,x,s):
    global cap
    original=cap
    t=time.perf_counter()
    choice,pred=select(x) if n=='auto' else (n,None)
    cost=time.perf_counter()-t if n=='auto' else 0.
    try:
        cap=original-cost
        a=run(choice,x,s,0)
    finally:cap=original
    return dict(**a,choice=choice,prediction=pred,selection=cost)
maps={f'{i:02}_{t}':case(t,115150000+100*i+j) for i in range(12) for j,t in enumerate(types)}
hashes={k:p.base.fingerprint(x) for k,x in maps.items()}
assert len(set(hashes.values()))==84
for folder in [dev,old.OUT.with_name('20261215_TSP400_阶段5D独立分工'),old.OUT,old.previous.OUT,old.prior.OUT]:
    with np.load(folder/'cases.npz') as f:assert not set(hashes.values()).intersection(p.base.fingerprint(f[k]) for k in f.files)
protocol=dict(code=digest(Path(__file__)),router=digest(here/'stage5f_router.py'),model=digest(out/'model.json'),stage5d=digest(d),stage5c=digest(source),hashes=hashes,types=types,arms=arms,cap=cap,api_calls=0,
 design='12 new maps per family, three paired seeds. Auto uses only coordinates, deduct actual selection from cap. Primary: shorter pooled length than ALL fixed policies, all paired stratified map bootstrap 95% lower bounds positive (10000 resamples) with at least 2 roles used. Classification diagnostic only.')
if (out/'protocol.json').exists():
    assert read(out/'protocol.json')==protocol
    with np.load(out/'cases.npz') as f:assert all(np.array_equal(f[k],x) for k,x in maps.items())
else:
    np.savez(out/'cases.npz',**maps);save(out/'protocol.json',protocol)
def check():
    if (out/'STOP').exists() or p.segmented.power_status()['ac_line']!=1:raise InterruptedError('STOP or AC disconnected')
def validate(row,key,s):
    assert row['key']==key and row['seed']==s and set(row['data'])==set(arms)
    for n,a in row['data'].items():
        assert sorted(a['route'])==list(range(400))
        y=maps[key][a['route']]
        assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-a['length'])<1e-7
        assert all(t+a['selection']<=cap+1e-10 for t,l in a['events'])
        assert abs(a['length']-min(l for t,l in a['events']))<1e-9
        if n=='auto':assert select(maps[key])==(a['choice'],a['prediction'])
def main():
    check()
    for n in arms:trial(n,case('uniform',115149999),116000000)
    z=np.zeros((12,7,3,4));rows=[];costs=[];roles=[];correct=[];matches=[];warn=0
    for i,(key,x) in enumerate(maps.items()):
        order=arms.copy();random.Random(781+i%7).shuffle(order)
        for g in range(3):
            check()
            file=out/f'{key}_{g}.json'
            s=121000000+i*12000+g*3500
            if not file.exists():
                data={};rot=(i//7+g)%4
                for n in order[rot:]+order[:rot]:
                    check()
                    with warnings.catch_warnings(record=True) as log:
                        warnings.simplefilter('once')
                        data[n]=trial(n,x,s)
                        data[n]['warnings']=[str(w.message) for w in log]
                check()
                row=dict(key=key,seed=s,data=data)
                validate(row,key,s);save(file,row)
            row=read(file);validate(row,key,s)
            for j,n in enumerate(arms):
                a=row['data'][n];warn+=bool(a['warnings'])
                z[i//7,i%7,g,j]=a['length']
                rows.append([key,types[i%7],g,s,n,a['choice'],a['prediction'],a['length'],a['selection'],a['elapsed'],len(a['warnings'])])
            a=row['data']['auto'];costs.append(1000*a['selection'])
            if not g:
                roles.append(a['choice']);correct.append(a['prediction']==types[i%7]);matches.append(a['choice']==m['roles'][i%7])
            done=3*i+g+1
            save(out/'state.json',dict(status='running',completed=done,total=252,pid=os.getpid(),updated=time.strftime('%F %T')))
            print(time.strftime('%T'),done,key,flush=True)
    table(out/'per_seed.csv',[['map','type','group','seed','arm','choice','prediction','length','selection_seconds','solver_elapsed','warnings']]+rows)
    means=z.mean(2);fixed=means[:,:,:3].mean((0,1)).argmin()
    draw=np.random.default_rng(51716).integers(12,size=(10000,12,7))
    def gain(ref):
        a=means[:,:,3];b=means[:,:,ref]
        f=lambda x:x[draw,np.arange(7)].mean((1,2))
        return [100*(1-a.mean()/b.mean()),*np.percentile(100*(1-f(a)/f(b)),[2.5,97.5])]
    gains={n:gain(j) for j,n in enumerate(arms[:3])}
    ok=bool(all(v[1]>0 for v in gains.values()) and len(set(roles))>=2)
    result=dict(gains=gains,best=arms[fixed],passed=ok,means=means.mean(0).tolist(),family_correct=sum(correct),role_correct=sum(matches),choices={n:roles.count(n) for n in arms[:3]},median_ms=np.median(costs),warning_runs=warn)
    save(out/'summary.json',result)
    lines=['# 阶段 5F 自动角色路由独立复验','', '84 张新图，每图三个种子。自动组仅输入坐标，识别耗时计入 1.25 秒。','', '按预设条件'+('通过' if ok else '未通过')+'。最佳固定算法为 '+arms[fixed]+'。','']
    for title,v in gains.items():lines.append('相对 '+title+' 的路线缩短 %.4f%%，95%% 区间 [%.4f%%, %.4f%%]。'%tuple(v))
    lines+=['',f"分布识别正确 {sum(correct)}/84，符合预设角色 {sum(matches)}/84，选择耗时中位数 {np.median(costs):.3f} 毫秒。出现警告的运行有 {warn} 次。",'','先合并同图三个种子，再分层配对重采样一万次。仅覆盖七类 TSP400 合成地图，未验证跨规模迁移或 EoH 搜索收益。','','|地图|radius|split|bridge|自动|','|---|---:|---:|---:|---:|']
    for j,t in enumerate(types):lines.append('|'+ '|'.join([t,*[f'{v:.5f}' for v in result['means'][j]]])+'|')
    (out/'阶段5F实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    save(out/'state.json',dict(status='completed',completed=252,total=252,passed=ok))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(out/'state.json',dict(status='paused' if isinstance(e,InterruptedError) else 'error',completed=len(list(out.glob('??_*_?.json'))),total=252,reason=str(e)))
        raise
