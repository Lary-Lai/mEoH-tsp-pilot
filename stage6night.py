"""Overnight bounded LLM heuristic evolution; all search outcomes are retained."""
import sys,os,random,json,time,http.client,warnings,datetime,inspect
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import stage6b as b
from stage6b import c,g,np,read,save,table,digest,cdist,trial,gain
import meoh_adapter as ma
from stage6watch import out
arms=['quality_only','pareto','meoh']
roles=['nearest','radius','split','bridge','double_end','regret','axis_bands','polar','split3','split8']
cfg={}
original=b.solve
def solve(name,x,s,budget):
    if name not in cfg:return original(name,x,s,budget)
    start=time.perf_counter();rule=cfg[name];d=cdist(x,x)
    near=d.argsort(1)[:,1:1+rule['width']]
    k=rule['rank'];scale=np.maximum(np.partition(d,k,axis=1)[:,k],1e-10)
    w=d/scale[None,:]**rule['power']
    w*=1+rule['mismatch']*np.abs(scale[:,None]-scale[None,:])/(scale[:,None]+scale[None,:])
    events=[];i=0
    while time.perf_counter()-start<budget:
        seed=s+i;i+=1
        op=rule['alternate'] if i%rule['period']==0 else rule['base']
        if op=='radius':r=g.build(1,x,w,seed)
        elif op=='split':r=g.build(2,x,w,seed)
        elif op=='bridge':r=g.bridge(x,w,seed)
        else:r=b.construct(op,x,w,seed)
        for _ in range(rule['passes']):r=g.polish(r,d,near)
        if rule['repair']:r=b.improve('radius_relocate',r,d,near)
        length=d[r,np.roll(r,-1)].sum();stamp=time.perf_counter()-start
        if stamp<=budget and (not events or length<events[-1][1]):events.append([stamp,length]);route=r.tolist()
    return dict(length=events[-1][1],route=route,events=events,elapsed=time.perf_counter()-start)
b.solve=solve
def check():
    if (out/'STOP').exists() or (b.out/'STOP').exists() or g.p.segmented.power_status()['ac_line']!=1:raise InterruptedError('power or pause')
def log(stage,**info):
    save(out/'state.json',dict(stage=stage,updated=time.strftime('%F %T'),pid=os.getpid(),**info))
def frozen(f,v):
    if f.exists():assert read(f)==v
    else:save(f,v)
def execute(stage,key,x,seed,policy,code,router_time=0.):
    check();f=out/stage/(key+'_'+str(seed)+'_'+code+'.json')
    if f.exists():v=read(f)
    else:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('once')
            v=solve(b.A[policy[0][0]],x,seed,1.25-router_time)
            v.update(selected=b.A[policy[0][0]],selection=router_time,router_time=router_time)
            v.update(key=key,seed=seed,policy=code,warnings=[str(t.message) for t in w])
    assert v['key']==key and v['policy']==code and v['seed']==seed and v['selected'] in [b.A[i] for i in policy[0]]
    assert sorted(v['route'])==list(range(len(x)))
    y=x[v['route']]
    assert abs(np.linalg.norm(y-np.roll(y,1,0),axis=1).sum()-v['length'])<1e-7
    assert max(t for t,l in v['events'])+v['selection']<=1.25+1e-10 and abs(min(l for t,l in v['events'])-v['length'])<1e-7
    if not f.exists():check();save(f,v)
    return v
def feedback(ids,metrics):
    return [dict(name=k,rule=cfg.get(k,k),quality=round(float(metrics[k][0]),5),complement=round(float(metrics[k][1]),5)) for k in ids]
def proposal(code,parents,history,mode,seed):
    f=out/'api'/(code+'.json');marker=f.with_suffix('.pending')
    if f.exists():return read(f)['rule']
    check()
    if marker.exists():raise RuntimeError('Unconfirmed request '+code)
    if len(list((out/'api').glob('*.json')))>=84:raise RuntimeError('request ceiling')
    rng=random.Random(seed)
    menu=[]
    for i in range(20):
        r=dict(base=rng.choice(roles),alternate=rng.choice(roles),period=rng.choice([2,3,5,8]),width=rng.choice([8,12,16,24,32]),rank=rng.choice([4,8,12,20,32]),power=rng.choice([-.15,0,.15,.3,.45,.6]),mismatch=rng.choice([0,.15,.4,.8]),passes=rng.choice([1,2,3]),repair=rng.choice([0,1]))
        if i<12:
            parent=rng.choice(parents)['rule']
            if isinstance(parent,dict):
                for k in rng.sample(list(r),5):r[k]=parent[k]
            elif parent in roles:r['base']=parent
        if r not in menu and r not in [v['rule'] for v in history]:menu.append(r)
    prompt=('Design a Euclidean TSP heuristic by selecting one child from the bounded mutation menu. '
      'Output JSON {"choice":integer} zero based. No code. Repeated tours in 1.25 seconds, alternate every period, '
      'construction edge weight distance / target k-neighbor radius^power with k=rank, mismatch penalizes density difference, '
      'width=nearest set for 2opt, passes=16-move batches, repair adds relocation. '
      'Maximize '+mode+'. Quality is percent shortening vs radius. Complement is out of fold routed improvement when added to split. '
      'Seek new strong children based on parent and prior results. '+json.dumps(dict(parents=parents,previous=history,menu=menu)))
    body=dict(model='deepseek-flash',messages=[dict(role='user',content=prompt)],temperature=.8,max_tokens=128,thinking={'type':'disabled'},response_format={'type':'json_object'})
    for retry in range(3):
        check()
        conn=http.client.HTTPSConnection('api.deepseek.com',timeout=65)
        try:
            conn.connect();save(marker,dict(code=code,attempt=retry))
            conn.request('POST','/v1/chat/completions',json.dumps(body),{'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY'],'Content-Type':'application/json'})
            resp=conn.getresponse();status=resp.status;payload=resp.read()
        finally:conn.close()
        if status==200:break
        marker.unlink()
        if status not in [429,500,502,503,504] or retry==2:raise RuntimeError('HTTP '+str(status))
        time.sleep(12*(retry+1))
    reply=json.loads(payload)
    try:
        j=json.loads(reply['choices'][0]['message']['content'])['choice']
        assert type(j)==int and 0<=j<len(menu)
    except (KeyError,IndexError,ValueError,AssertionError,TypeError):j=None
    rule=menu[j] if j is not None else None
    save(f,dict(code=code,model=reply.get('model'),usage=reply.get('usage'),prompt=prompt,choice=j,rule=rule))
    marker.unlink()
    return rule
def metrics(L,X,S):
    P=np.empty_like(L)
    for k in range(2):
        te=np.arange(len(L))//21==k
        P[te]=c.infer(4,X[te],S[te],c.fit(4,X[~te],S[~te],100*(L[~te]/L[~te,1,None]-1)))
    return {n:(float(gain(L[:,j],L[:,0]).mean()),float(gain(np.where(P[:,j]<P[:,1],L[:,j],L[:,1]),L[:,1]).mean())) for j,n in enumerate(b.A) if j!=1}
def select(ids,scores,arm,count):
    structures={n:frozenset(['tour','2opt']+([cfg[n]['base'],cfg[n]['alternate'],'repair'+str(cfg[n]['repair']),'passes'+str(cfg[n]['passes']),'density'+str(cfg[n]['power']>0)] if n in cfg else [n])) for n in ids}
    distinct=[];seen=set()
    for n in ids:
        if scores[n] not in seen:distinct.append(n);seen.add(scores[n])
    if len(distinct)<=count:return (distinct+[n for n in ids if n not in distinct])[:count]
    return ma.select(distinct,{n:tuple(-x for x in scores[n]) for n in distinct},structures,count)[arm]
def pipeline():
    assert read(b.out/'state.json')['status']=='completed'
    passed=read(b.out/'state.json')['passed']
    for tag in ['api','search','holdout']:(out/tag).mkdir(exist_ok=True)
    plan=dict(code=digest(Path(__file__)),source=digest(b.out/'protocol.json'),result=digest(b.out/'comparisons.csv'),sixB_passed=passed,
        status='pilot' if passed else 'exploratory after 6B nonpass',model='deepseek-flash',api_proposals=84,search_seeds=[0,1,2],
        design='6C three isolated pilot proposals. 6D three arms x three runs x three generations x three proposals. Same 42 development maps and one common seed per map, 1.25s each. 6B original pool evaluated once on these maps. Population selection and two additions use respective policies. 6E freeze split plus two roles per arm/run and retrain router. 84 new maps x3 seeds. Primary Pareto vs quality mean paired gain across search runs; require lower 95% stratified map bound positive and all three run means positive. MEoH and original G4 secondary. Conditional on search seeds. No retuning.')
    frozen(out/'protocol.json',plan)
    dev=b.maps_for('dev',2);X=np.array([c.inputs(x,4) for x in dev.values()]);S=np.log2(np.array([len(x) for x in dev.values()])[:,None]/400)
    L=np.array([[read(b.out/'dev'/f'{key}_0_{n}.json')['length'] for n in b.A] for key in dev])
    baseids=[n for n in b.A if n!='split']
    baseline=metrics(L,X,S)
    def add(code,rule):
        nonlocal L
        if rule is None:return
        cfg[code]=rule;b.A.append(code)
        v=[execute('search',key,x,601000000+i*40000,([len(b.A)-1],None),code)['length'] for i,(key,x) in enumerate(dev.items())]
        L=np.column_stack((L,v))
    for j in range(3):
        code='pilot'+str(j);log('6C',proposal=j+1,sixB=passed)
        first=read(b.out/'freeze.json')['nominations']['pareto' if passed else 'quality']
        add(code,proposal(code,feedback([n for n in first if n!='split'],baseline),[],'quality and complement',916+j))
    pilot=[n for n in cfg if n.startswith('pilot')]
    if not pilot:raise RuntimeError('no valid pilot')
    save(out/'pilot.json',feedback(pilot,metrics(L,X,S)))
    pools={};trace=[];hist={(r,a):[] for r in range(3) for a in arms}
    for generation in range(3):
        for run in range(3):
            for j in range(3):
                for h in range(3):
                    arm=arms[(h+run+j+generation)%3];history=hist[run,arm]
                    code=f'r{run}_{arm}_{generation}_{j}';log('6D',current=code,complete=sum(map(len,hist.values())))
                    scores=metrics(L,X,S)
                    candidates=baseids+history
                    if not generation:pop=random.Random(487+run).sample(baseids,6)
                    else:pop=select(candidates,scores,arm,6)
                    parents=random.Random(8781+run*200+generation*10+j).sample(pop,2)
                    mode='quality' if arm=='quality_only' else 'quality and complement'
                    rule=proposal(code,feedback(parents,scores),feedback(history,scores),mode,89300+run*100+generation*10+j)
                    add(code,rule)
                    if rule is not None:history.append(code)
                    trace.append([code,arm,run,generation,'|'.join(parents),rule is not None])
    scores=metrics(L,X,S);table(out/'lineage.csv',[['id','arm','run','generation','parents','valid']]+trace)
    save(out/'objectives.json',scores)
    checks={}
    for (run,arm),history in hist.items():
        if len(history)<2:raise RuntimeError('insufficient proposals')
        picks=select(history,scores,arm,2);pool=[1]+[b.A.index(n) for n in picks]
        bmodel=b.fit(X,S,L[:,pool]);checks[f'{arm}_{run}']=(pool,bmodel)
        pools[f'{arm}_{run}']=dict(roles=[b.A[i] for i in pool],model={k:v.tolist() for k,v in bmodel.items()})
    checks['G4']=([0,1,2],{k:np.array(v) for k,v in read(b.hd/'G4.json').items()})
    frozen(out/'freeze.json',dict(pools=pools,configs=cfg,source=digest(out/'protocol.json')))
    test=b.maps_for('independent',4)
    # Use a separate coordinate seed range, never 6B holdout coordinates.
    test={key:g.generate(len(x),key.split('_',2)[2],811000000+i*100) for i,(key,x) in enumerate(test.items())}
    hashes={k:g.p.base.fingerprint(x) for k,x in test.items()}
    assert len(set(hashes.values()))==84 and not set(hashes.values()).intersection(read(b.out/'protocol.json')['hashes'].values())
    frozen(out/'holdout_maps.json',hashes)
    if not (out/'cases.npz').exists():np.savez(out/'cases.npz',**test)
    rows=[['map','seed','arm','choice','length','selection','elapsed','warnings']]
    V={n:np.empty((84,3)) for n in checks}
    for i,(key,x) in enumerate(test.items()):
        for j in range(3):
            s=841000000+20000*(3*i+j)
            order=list(checks);random.Random(s).shuffle(order)
            for n in order:
                pool,model=checks[n]
                # Output dimensions are local to each compact, retrained portfolio.
                t=time.perf_counter()
                action=int(c.infer(4,c.inputs(x,4)[None,:],np.array([[np.log2(len(x)/400)]]),model)[0].argmin())
                elapsed=time.perf_counter()-t;role=pool[action]
                v=execute('holdout',key,x,s,([role],None),n,elapsed)
                valid=[l for t0,l in v['events'] if t0+v.get('router_time',elapsed)<=1.25]
                V[n][i,j]=min(valid)
                rows.append([key,s,n,v['selected'],V[n][i,j],v.get('router_time',elapsed),v['elapsed'],len(v['warnings'])])
            log('6E',completed=i*3+j+1,total=252)
    table(out/'holdout.csv',rows)
    report(V,passed)
def report(V,passed):
    api=[read(f) for f in (out/'api').glob('*.json')]
    summary=dict(sixB_passed=passed,calls=len(api),valid=sum(v['rule'] is not None for v in api),tokens=sum((v.get('usage') or {}).get('total_tokens',0) for v in api))
    draw=np.random.default_rng(61619).integers(4,size=(10000,4,21))
    lines=['# 阶段 6C 至 6E 夜间实验','','6B 主检验'+('通过。' if passed else '未通过。本次后续结果按探索性试验解释。'),f"共收到 {summary['calls']} 个模型响应，{summary['valid']} 个有效选择，记录 {summary['tokens']} tokens。使用 DeepSeek 在受限算子组合菜单中选择子代，不执行生成的源代码。",'','每组 3 个搜索种子，每个种子 3 代、每代 3 个提案。每个组合保留 split 和两个生成角色。搜索使用 42 张开发图和一个配对种子。最终评估使用 84 张新图，每图 3 个求解种子。路由计入 1.25 秒。正值表示左组路线更短。','',
    '|左组|对照|平均缩短 %|95% 区间 %|三个搜索种子 %|','|---|---|---:|---:|---|']
    for left,right in [('pareto','quality_only'),('meoh','quality_only'),('pareto','meoh'),('pareto','G4'),('quality_only','G4'),('meoh','G4')]:
        dif=np.array([gain(V[f'{left}_{r}'].mean(1),V[right if right=='G4' else f'{right}_{r}'].mean(1)) for r in range(3)])
        mu=dif.mean();ci=np.percentile(dif.mean(0).reshape(4,21)[draw,np.arange(21)].mean((1,2)),[2.5,97.5])
        v=dict(mean=mu,ci=ci.tolist(),seeds=dif.mean(1).tolist(),supported=bool(ci[0]>0 and dif.mean(1).min()>0))
        summary[left+'_vs_'+right]=v
        lines.append(f"|{left}|{right}|{mu:.4f}|[{ci[0]:.4f}, {ci[1]:.4f}]|"+', '.join(f'{q:.4f}' for q in v['seeds'])+'|')
    summary['primary']=summary['pareto_vs_quality_only']['supported']
    lines+=['','Pareto 相对单目标的预设检验'+('达到门槛。' if summary['primary'] else '未达到门槛。'),'先对求解种子取平均，再在地图上计算百分比差，最后对三个搜索种子和地图取平均。按规模和分布分层配对重采样，区间限于当前搜索种子。其余比较为探索性分析。m-EoH 使用项目已有种群与结构适配器，不等同论文完整复现。与 G4 的对照用于判断是否有应用收益。']
    save(out/'summary.json',summary)
    (out/'夜间实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    log('completed',primary=summary['primary'])
if __name__=='__main__':
    try:pipeline()
    except InterruptedError:
        log('paused');sys.exit(75)
    except Exception as e:
        log('error',reason=type(e).__name__);raise
