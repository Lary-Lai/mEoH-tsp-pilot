import sys,time,os,random,json,http.client
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
session_key=os.environ.pop('DEEPSEEK_API_KEY','')
from stage7b_verified import *
if session_key:os.environ['DEEPSEEK_API_KEY']=session_key
arms=['quality_only','pareto','meoh']
api=out/'api';api.mkdir(exist_ok=True)
def prompt(menu,parents,history,group):
    desc='maximize Q only' if group=='quality_only' else 'seek diverse high Q and high C Pareto children'
    return ('Choose one Euclidean TSP heuristic child. Return only JSON {"choice":integer}, zero based index. '+desc+'. Q=percent shorter standalone than R0. C=percent shorter after adding child to frozen C8 compared with C8; all pay serial trials 150ms on 200/400 cities or 100ms on 600, winner continues. Total 1250ms. Alternate every period; density edge cost distance/target kth radius^power times mismatch penalty. Width for 2opt. Same repair and polish. '+json.dumps(dict(parents=parents,results=history,menu=menu)))
def proposal(name,group,seed,parents,hist):
    path=api/(name+'.json');pending=path.with_suffix('.pending')
    if path.exists():
        assert read(path)['choice'] is not None
        return read(path)
    rng=random.Random(seed);menu=[]
    for _ in range(120):
        rule=rng.choice(parents).copy()
        variants=dict(base=h.roles,alternate=h.roles,period=[2,3,4,5,8],width=[12,16,20,24,28,32],rank=[4,8,12,16,20,24,32],power=[0,.15,.3,.45,.6],mismatch=[0,.15,.4,.8])
        for k in rng.sample(list(variants),rng.randint(1,4)):rule[k]=rng.choice(variants[k])
        if rule not in menu+parents+[v['rule'] for v in hist]+[bank[a] for a in roles[:4]]:menu.append(rule)
        if len(menu)==16:break
    assert menu
    if group=='quality_only':hist=[{k:v for k,v in row.items() if k!='C'} for row in hist]
    text=prompt(menu,parents,hist,group);usage={};choice=None;err=''
    if not pending.exists() and os.getenv('DEEPSEEK_API_KEY') and not (api/'offline').exists():
        check();save(pending,dict(id=name))
        try:
            conn=http.client.HTTPSConnection('api.deepseek.com',timeout=45)
            body=dict(model='deepseek-flash',messages=[dict(role='user',content=text)],temperature=.8,max_tokens=128,thinking={'type':'disabled'},response_format={'type':'json_object'})
            conn.request('POST','/v1/chat/completions',json.dumps(body),{'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY'],'Content-Type':'application/json'})
            res=conn.getresponse();data=res.read();conn.close()
            if res.status!=200:
                err='HTTP '+str(res.status)
                if res.status in (400,401,402,403,404):(api/'offline').touch()
            else:
                response=json.loads(data);usage=response.get('usage',{})
                j=json.loads(response['choices'][0]['message']['content'])['choice']
                if type(j)==int and 0<=j<len(menu):choice=j
        except Exception as e:err=type(e).__name__
    if choice is None:raise RuntimeError(name+' '+(err or 'no valid model response or pending'))
    rec=dict(id=name,group=group,prompt=text,rule=menu[choice if choice is not None else 0],choice=choice,usage=usage,error=err)
    save(path,rec);return rec
def plan():
    files=[Path(__file__),Path(__file__).with_name('stage7b_verified.py'),Path(h.__file__),Path(c.__file__),Path(r.__file__),Path(h.ma.__file__),ref/'manifest.json',h.out/'freeze.json']
    fixed(out/'night_plan.json',dict(files={str(p):digest(p) for p in files},arms=arms,api_max=81,design='Exploratory regardless of B. Same C8 parent pool. 3 search seeds x3 generations x3 children each group, parent population 3. Fixed 3 passes+repair. 42 new maps with common seed each; Q vs R0 and C vs C8 actual addition, both timed 1250ms. Q only gets Q feedback; dual nominees maximize C among retained survivors. One nominee per arm and run. Final 84 independent maps x3 paired seeds. Primary Pareto vs Q and C8, secondary MEoH. Average per-map ratios across runs. Require both >=0.10%, stratified lower bounds >0, all search and solver means >0, >=95% full trials. No deployment if mixed fallback. Default frozen C8.'))
def search():
    dev=maps('D',2);nom={};records=[];meta={};scores={}
    def evaluate_rule(name,rule):
        vals=[]
        for i,(k,x) in enumerate(dev.items()):
            s=1810000000+i*30000
            args=[('solo',None,rule or bank[roles[0]]),('pool',rule,None)]
            if (i+sum(map(ord,name)))%2:args.reverse()
            pair={a:unit('D',k,x,s,name+'_'+a,b,j)['length'] for a,b,j in args}
            vals.append([pair['solo'],pair['pool']])
            if i%7==6:status('D',candidate=name,finished=len(records),maps=i+1,total_proposals=81)
        return np.array(vals)
    baseline=evaluate_rule('base',None)
    for run in range(3):
        ids={a:[] for a in arms};parents={a:[bank[q] for q in roles[:4]] for a in arms}
        for gen in range(3):
            for step in range(3):
                for group in arms[(run+step)%3:]+arms[:(run+step)%3]:
                    name=f's{run}_{group}_{gen}_{step}';hist=[meta[i] for i in ids[group]]
                    rec=proposal(name,group,771000+100*run+10*gen+step,parents[group],hist)
                    h.cfg[name]=rule=rec['rule'];v=evaluate_rule(name,rule)
                    q,cc=gain(v,baseline).mean(0);scores[name]=(float(q),float(cc))
                    meta[name]=dict(name=name,rule=rule,Q=float(q),C=float(cc));ids[group].append(name)
                    records.append([name,group,run,gen,step,q,cc,rec['choice'] is not None,rec['usage'].get('total_tokens',0)])
                    table(out/'D_scores.csv',[['name','arm','run','generation','step','Q','C','LLM','tokens']]+records)
                    print(time.strftime('%T'),len(records),name,q,cc,flush=True)
            for group in arms:
                np.random.seed(771000+run*10+gen)
                survivors=h.select(ids[group],scores,group,3)
                parents[group]=[h.cfg[a] for a in survivors]
                save(out/f'population_{run}_{gen}_{group}.json',dict(survivors=survivors))
                if gen==2:
                    pick=max(survivors,key=lambda i:scores[i][0] if group=='quality_only' else (scores[i][1],scores[i][0]))
                    nom[group+str(run)]=meta[pick]
    frozen=dict(nominations=nom,valid_llm=sum(int(row[-2]) for row in records),tokens=sum(row[-1] for row in records))
    fixed(out/'E_freeze.json',frozen);return frozen
def summarize(z,fr):
    res={};rng=np.random.default_rng(7719);ix=rng.integers(4,size=(20000,4,21))
    for a,b in [('pareto','quality_only'),('pareto','C8'),('quality_only','C8'),('meoh','quality_only'),('meoh','C8'),('meoh','pareto')]:
        x=np.array([z[a+str(i)] for i in range(3)]);y=np.array([z[b if b=='C8' else b+str(i)] for i in range(3)])
        d=gain(x.mean(2),y.mean(2));runs=d.mean(1);s=gain(x,y).mean((0,1))
        lo,hi=np.percentile(d.mean(0).reshape(4,21)[ix,np.arange(21)].mean((1,2)),[2.5,97.5])
        res[a+' vs '+b]=dict(avg=d.mean(),low=lo,high=hi,runs=runs.tolist(),seeds=s.tolist(),passed=bool(d.mean()>=.1 and lo>0 and min(s)>0 and min(runs)>0))
    complete={}
    for a in z:
        files=list((out/'E').glob('*_'+a+'.json'));assert len(files)==252
        complete[a]=sum(all(t['length'] is not None for t in read(p)['trials']) for p in files)/252
    ok=bool(fr['valid_llm']==81 and min(complete.values())>=.95 and all(res['pareto vs '+a]['passed'] for a in ['C8','quality_only']))
    result=dict(comparisons=res,complete=complete,passed=ok,valid_llm=fr['valid_llm'],tokens=fr['tokens'])
    save(out/'summary.json',result)
    b=read(out/'B_summary.json')
    lines=['# 阶段 7 夜间实验','','## 7B 历史提名实测','',f"互补提名相对质量提名改善 {b['C_Q']['avg']:.4f}%，相对 C8 改善 {b['C_C8']['avg']:.4f}%，去掉均匀分布后相对 C8 改善 {b['C_C8']['other']:.4f}%。7B "+('通过' if b['passed'] else '未通过，以下搜索仅作探索。'),'','## 7C 至 7E 等预算进化与冻结复验','',f"有效模型选择 {fr['valid_llm']}/81，记录 {fr['tokens']} tokens。无效请求会暂停。三个搜索种子各三代，每代三名子代。每名在 42 张开发图同时测独立质量与真实组合收益。单目标只看质量，双目标按各自种群规则选父代，从末代保留者中按组合收益提名。",'','84 张不同于开发集与 7B 的新图，每图三个求解种子。先合并图内求解种子，再平均各搜索种子的配对缩短率。区间按规模和分布重采样，仅适用于本轮三个搜索种子。正数为前者更短。','','|比较|缩短 %|95% 区间 %|三次搜索 %|','|---|---|---|---|']
    for k,v in res.items():lines.append(f"|{k}|{v['avg']:.4f}|[{v['low']:.4f}, {v['high']:.4f}]|"+', '.join(f'{x:.4f}' for x in v['runs'])+'|')
    lines+=['','Pareto 对单目标和 C8 的联合门槛'+('通过' if ok else '未通过')+'。默认保留 C8。模型不参与求解。比较同时改变了搜索目标和末代提名方式，不能单独归因于进化算子。']
    (out/'阶段7夜间实验报告.md').write_text('\n'.join(lines),encoding='utf8');status('completed',passed=ok)
def main():
    plan()
    while not (out/'B_summary.json').exists():
        check()
        if (out/'state.json').exists() and read(out/'state.json')['stage']=='error':raise RuntimeError('B stopped')
        time.sleep(10)
    check();status('C');h.ma.compatibility_check()
    if not os.getenv('DEEPSEEK_API_KEY'):raise RuntimeError('credential missing')
    fr=search()
    arms={'C8':None,**{k:v['rule'] for k,v in fr['nominations'].items()}}
    z=evaluate('E',maps('E',4),arms);summarize(z,fr)
if __name__=='__main__':
    try:main()
    except BaseException as e:status('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e));raise
