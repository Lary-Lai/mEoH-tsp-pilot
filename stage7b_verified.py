import sys,time,os,random,warnings,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage6hdef import c,r,g,h,f,np,read,save,table,digest,fixed,roles,clock,gain,old,contrast
out=c.out.parent/'20261217_阶段7夜间角色路由EoH'
out=out/'正式重跑'
out.mkdir(exist_ok=True)
_construct=h.b.construct
def routed_construct(op,x,w,seed):
    if op=='radius':return g.build(1,x,w,seed)
    return _construct(op,x,w,seed)
h.b.construct=routed_construct
ref=c.out.parent/'20261216_阶段6HG3联合分析与冻结'/'C8_reference_v1'
base=read(ref/'policy.json')
assert base==old and roles[:4]==read(ref/'manifest.json')['roles']
for a in roles[:4]:assert h.cfg[a]==read(ref/'roles_and_router.json')['configs'][a]
bank=read(h.out/'freeze.json')['configs']
def check():
    if (out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('power/STOP')
def status(stage,**kw):
    save(out/'state.json',dict(stage=stage,time=time.strftime('%F %T'),pid=os.getpid(),**kw))
def solve(x,s,rule=None,solo=None):
    if solo is not None:
        h.cfg['extra7']=solo
        return h.solve('extra7',x,s,1.25)
    conf=base
    if rule is not None:
        if len(roles)==4:roles.append('extra7')
        h.cfg['extra7']=rule
        conf={n:[pool+'4',ms,guard] for n,(pool,ms,guard) in base.items()}
    return c.trial(x,s,'final',conf)
def maps(tag,count):
    k=['B','D','E'].index(tag)
    data={f'{tag}{i:02}_{n}_{t}':g.generate(n,t,1021000000+k*100000+i*1000+n+q) for i in range(count) for n in [200,400,600] for q,t in enumerate(g.labels)}
    fp={key:g.p.base.fingerprint(x) for key,x in data.items()}
    assert len(set(fp.values()))==len(data)
    for folder in [c.out,r.out,r.prev,f.out,c.out.parent/'20261216_阶段6HDEF动态路由与独立确认',c.out.parent/'20261216_阶段6HG2潜力预测与试跑预算']:
        assert not set(fp.values()).intersection(read(folder/'protocol.json')['hashes'].values())
    for p in out.glob('maps_*.json'):
        if p.name!='maps_'+tag+'.json':assert not set(fp.values()).intersection(read(p).values())
    fixed(out/f'maps_{tag}.json',fp)
    if not (out/f'{tag}.npz').exists():np.savez(out/f'{tag}.npz',**data)
    return data
def unit(tag,key,x,s,arm,rule=None,solo=None):
    check();folder=out/tag;folder.mkdir(exist_ok=True);file=folder/f'{key}_{s}_{arm}.json'
    if file.exists():v=read(file)
    else:
        with warnings.catch_warnings(record=True) as logs:
            warnings.simplefilter('once');v=solve(x,s,rule,solo)
        v.update(map=key,seed=s,config=rule or solo,arm=arm,warnings=[str(w.message) for w in logs])
    assert (v['map'],v['seed'],v['arm'],v['config'])==(key,s,arm,rule or solo)
    assert sorted(v['route'])==list(range(len(x))) and max(t for t,l in v['events'])<=1.25 and min(l for t,l in v['events'])==v['length']
    y=x[v['route']];assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
    if not file.exists():check();save(file,v)
    return v
def evaluate(tag,data,arms):
    z={k:np.empty((len(data),3)) for k in arms};rows=[['map','seed','arm','length','elapsed','winner','warnings']]
    for i,(k,x) in enumerate(data.items()):
        order=list(arms);random.Random(7712+i).shuffle(order)
        for j in range(3):
            s=(1710000000 if tag=='B' else 1910000000)+(i*3+j)*30000
            for a in order[j:]+order[:j]:
                v=unit(tag,k,x,s,a,arms[a]);z[a][i,j]=v['length']
                rows.append([k,s,a,v['length'],v['elapsed'],v['winner'],len(v['warnings'])])
            status(tag,completed=len(rows)-1,total=len(arms)*len(data)*3)
        print(time.strftime('%T'),tag,i+1,flush=True)
    table(out/f'{tag}.csv',rows);return z
def main():
    rules={'C8':None,'Q':bank['r2_pareto_2_1'],'C':bank['r2_pareto_1_2']}
    fixed(out/'B_plan.json',dict(rules=rules,script=digest(Path(__file__)),design='84 new maps x 3 paired seeds, one extra role, full trial cost. C vs Q and C8 require positive stratified lower bounds and all seeds positive. Nonuniform sensitivity.'))
    check();data=maps('B',4);x=g.generate(200,'uniform',1050100011)
    for v in rules.values():solve(x,7122,v)
    z=evaluate('B',data,rules);result={}
    for a,b in [('C','Q'),('C','C8'),('Q','C8')]:
        m=contrast(z[a],z[b]);v=gain(z[a].mean(1),z[b].mean(1)).reshape(-1,7)
        m.update(uniform=v[:,0].mean(),other=v[:,1:].mean());result[a+'_'+b]=m
    result['passed']=all(result[k]['positive'] for k in ['C_Q','C_C8'])
    save(out/'B_summary.json',result);status('B_done',passed=result['passed'])
if __name__=='__main__':
    try:main()
    except BaseException as e:status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
