import sys,os,time,json,random,hashlib,csv,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
root=here.parent/'实验数据存放（标记时间内容）'
prev=root/'20261215_TSP400_阶段5D独立分工'
dest=root/'20261215_TSP400_阶段5E冻结角色独立复验'
dest.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf8'))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(f)
d=here/'c_tsp400_stage5d.py'
frozen=read(prev/'protocol.json')
assert digest(d)==frozen['code']
assert digest(here/'c_tsp400_stage5c_plus.py')==frozen['source']
# Import the frozen definitions only, without launching the previous trial.
exec(compile(d.read_text(encoding='utf-8-sig').split('solve,aco=')[0],str(d),'exec'))
out=dest
assert p.sha(old.PLAN)==frozen['previous'] and cap==1.25
p.torch.set_num_threads(1)
algs=names[1:]
primary=['radius','radius','bridge','radius','split','split','radius']
prior=read(prev/'summary.json')['picks']
assert types==frozen['types'] and prior==['radius','bridge','bridge','bridge','split','split','split']
maps={f'{i:02}_{t}':case(t,94150000+i*100+j) for i in range(12) for j,t in enumerate(types)}
hashes={k:p.base.fingerprint(x) for k,x in maps.items()}
assert len(set(hashes.values()))==84
for folder in [prev,old.OUT,old.previous.OUT,old.prior.OUT]:
    with np.load(folder/'cases.npz') as f:assert not set(hashes.values()).intersection(p.base.fingerprint(f[k]) for k in f.files)
protocol=dict(code=digest(Path(__file__)),stage5d=digest(d),stage5c=digest(source),hashes=hashes,types=types,algs=algs,cap=cap,primary=primary,secondary=prior,api_calls=0,
    design='Known types. Primary pooled route length gain vs radius. Secondary vs strongest fixed and 5D original rule vs radius. Paired stratified 10000 map bootstrap after averaging seeds. Require primary lower 95% bound >0 and >=2 distinct roles winning across all 3 seed groups in preselected types 0,2,4,5. No latency claims.')
if (out/'protocol.json').exists():
    assert read(out/'protocol.json')==protocol
    with np.load(out/'cases.npz') as f:assert all(np.array_equal(f[k],x) for k,x in maps.items())
else:
    np.savez(out/'cases.npz',**maps)
    save(out/'protocol.json',protocol)
def check():
    if (out/'STOP').exists() or p.segmented.power_status()['ac_line']!=1:raise InterruptedError('STOP or AC disconnected')
def validate(row,key,s):
    assert row['key']==key and row['seed']==s and set(row['data'])==set(algs)
    for a in row['data'].values():
        assert sorted(a['route'])==list(range(400))
        y=maps[key][a['route']]
        assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-a['length'])<1e-7
        assert abs(a['length']-min(l for t,l in a['events'] if t<=cap))<1e-10
def main():
    check()
    for n in algs:run(n,case('uniform',94149999),92000000,0)
    z=np.zeros((12,7,3,3));rows=[]
    for i,(key,x) in enumerate(maps.items()):
        base=algs.copy();random.Random(621+i).shuffle(base)
        for g in range(3):
            check()
            file=out/f'{key}_{g}.json'
            s=93000000+i*10000+g*3000
            if not file.exists():
                data={}
                for n in base[g:]+base[:g]:
                    check()
                    data[n]=run(n,x,s,0)
                check()
                row=dict(key=key,seed=s,data=data)
                validate(row,key,s);save(file,row)
            row=read(file);validate(row,key,s)
            for j,n in enumerate(algs):
                a=row['data'][n]
                z[i//7,i%7,g,j]=a['length']
                rows.append([key,types[i%7],g,s,n,a['length'],a['elapsed']])
            done=3*i+g+1
            save(out/'state.json',dict(status='running',completed=done,total=252,pid=os.getpid(),updated=time.strftime('%F %T')))
            print(time.strftime('%T'),done,key,flush=True)
    with (out/'per_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['map','type','group','seed','candidate','length','elapsed']);w.writerows(rows)
    means=z.mean(2);fixed=means.mean((0,1)).argmin()
    idx=np.arange(7);draw=np.random.default_rng(51715).integers(12,size=(10000,12,7))
    def gain(rule,ref):
        a=means[:,idx,[algs.index(n) for n in rule]];b=means[:,:,ref]
        f=lambda x:x[draw,idx].mean((1,2))
        return [100*(1-a.mean()/b.mean()),*np.percentile(100*(1-f(a)/f(b)),[2.5,97.5])]
    win=z.mean(0).argmin(2)
    rep=[j for j in [0,2,4,5] if np.all(win[j]==algs.index(primary[j]))]
    v=gain(primary,0)
    ok=bool(v[1]>0 and len(set(primary[j] for j in rep))>=2)
    result=dict(primary_vs_radius=v,primary_vs_best=gain(primary,fixed),best=algs[fixed],original_vs_radius=gain(prior,0),replicated=[types[j] for j in rep],passed=ok,means=means.mean(0).tolist(),winners=[[algs[k] for k in w] for w in win])
    save(out/'summary.json',result)
    lines=['# 阶段 5E 冻结角色独立复验','', '84 张新图，每图三个配对种子，单次 1.25 秒。按已知类别选择算法，未评估自动识别开销。','', '按预设条件'+('通过' if ok else '未通过')+'。','']
    for title,k in [('主规则相对 radius','primary_vs_radius'),('主规则相对最佳固定算法 '+algs[fixed],'primary_vs_best'),('5D 原规则相对 radius','original_vs_radius')]:
        lines.append(title+' 的路线缩短 %.4f%%，95%% 区间 [%.4f%%, %.4f%%]。'%tuple(result[k]))
    lines+=['','先合并同图三个种子，再按类型对地图配对重采样一万次。只用主规则与 radius 的比较做主要检验。','','|地图|radius|split|bridge|预选|三个种子组的赢家|','|---|---:|---:|---:|---|---|']
    for j,t in enumerate(types):lines.append('|'+ '|'.join([t,*[f'{m:.5f}' for m in result['means'][j]],primary[j],', '.join(result['winners'][j])])+'|')
    (out/'阶段5E实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    save(out/'state.json',dict(status='completed',completed=252,total=252,passed=ok))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(out/'state.json',dict(status='paused' if isinstance(e,InterruptedError) else 'error',completed=len(list(out.glob('??_*_?.json'))),total=252,reason=str(e)))
        raise

