"""Three-round DeepSeek evolution of distribution policies, with confidence fallback."""
from pathlib import Path
import sys
import json
import http.client
import getpass
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_tsp400_routing_portfolio as base

p,np,trial=base.p,base.np,base.trial
out=base.out/'online'
out.mkdir(exist_ok=True)
plan=base.plan
ids=base.ids
types=base.types


def route(points,fitted,policy):
    distance=np.sum(((fitted['x']-base.features(points))/fitted['scale'])**2,axis=1)
    votes=np.bincount(fitted['y'][np.argsort(distance)[:7]],minlength=4)
    return policy[int(votes.argmax())] if votes.max()>=policy[4] else policy[5]


def request(key,turn,feedback):
    path=out/f'round{turn}.json'
    if path.exists():
        return p.read(path)
    marker=path.with_suffix('.submitted')
    assert not marker.exists()
    prompt="""Design four distinct new TSP400 routing heuristics by mutation or recombination of previous policies. Return JSON {"policies":[[2,1,0,0,1,0],...]} only. Each policy has six integers. First four select solver 0,1,2 respectively for predicted anisotropic, cluster3, cluster5, uniform (each entry any of 0,1,2). Fifth is minimum confidence vote count 1..7 among 7 neighbors. Sixth is fallback solver 0..2 below confidence. Maximize saving percent and minimize fast quality loss pp. Miss increase <=5pp and quality loss <=0.25pp. Prefer robust gains over four batches. Propose unseen combinations. """+json.dumps(feedback)
    body=dict(model=plan['model'],messages=[dict(role='user',content=prompt)],max_tokens=400,
              temperature=.8,thinking=dict(type='disabled'),response_format=dict(type='json_object'))
    conn=http.client.HTTPSConnection('api.deepseek.com',timeout=90)
    try:
        conn.connect()
        p.write(marker,dict(turn=turn))
        conn.request('POST','/v1/chat/completions',json.dumps(body),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        response=conn.getresponse()
        payload=json.loads(response.read())
        if response.status!=200:
            raise RuntimeError(f'HTTP {response.status}')
        policies=json.loads(payload['choices'][0]['message']['content'])['policies']
        valid=[x for x in policies if isinstance(x,list) and len(x)==6 and all(type(v)==int and (1<=v<=7 if i==4 else 0<=v<=2) for i,v in enumerate(x))]
        receipt=dict(policies=valid[:4],usage=payload.get('usage',{}),feedback=feedback)
        p.write(path,receipt)
        return receipt
    finally:
        conn.close()


def evolve():
    assert not (trial.OUT/'summary.json').exists()
    key=getpass.getpass('Key: ').strip()
    assert key.startswith('sk-')
    cases,x,y,folds,values=base.training()
    votes=[]
    for i in range(len(cases)):
        subset=folds!=folds[i]
        fitted=base.model(x[subset],y[subset])
        d=np.sum(((fitted['x']-x[i])/fitted['scale'])**2,axis=1)
        votes.append(np.bincount(fitted['y'][np.argsort(d)[:7]],minlength=4))
    votes=np.array(votes)
    archive={}
    def evaluate(policy):
        indices=np.where(votes.max(1)>=policy[4],np.array(policy)[votes.argmax(1)],policy[5])
        a=values[np.arange(len(x)),indices]
        b=values[:,0]
        gains=[round(float(100*(1-a[folds==k,0].mean()/b[folds==k,0].mean())),3) for k in range(1,5)]
        archive[tuple(policy)]=dict(policy=policy,saving=100*(1-a[:,0].mean()/b[:,0].mean()),
            loss_pp=(a[:,2]-b[:,2]).mean(),miss_pp=100*(b[:,1]-a[:,1]).mean(),batches=gains)
    for j in range(3):
        evaluate([j]*4+[1,j])
    evaluate([2,1,0,0,1,0])
    def front():
        eligible=[a for a in archive.values() if a['miss_pp']<=5 and a['loss_pp']<=.25]
        return [a for a in eligible if not any(b['saving']>=a['saving'] and b['loss_pp']<=a['loss_pp']
                and (b['saving']>a['saving'] or b['loss_pp']<a['loss_pp']) for b in eligible)]
    tokens=0
    for turn in range(1,4):
        receipt=request(key,turn,dict(parents=front(),seen=list(archive)))
        for policy in receipt['policies']:
            evaluate(policy)
        tokens+=receipt['usage'].get('total_tokens',0)
        print(turn,len(archive),tokens,flush=True)
    winner=max(front(),key=lambda a:(a['saving'],-a['loss_pp']))
    assert not (trial.OUT/'summary.json').exists()
    p.write(out/'frozen.json',dict(protocol=p.sha(trial.PLAN),base=p.sha(base.frozen),script=p.sha(__file__),
            winner=winner,front=front(),archive=list(archive.values()),api_calls=3,tokens=tokens,model=plan['model']))
    print(winner)


def test():
    path=out/'frozen.json'
    receipt=p.read(path)
    file=trial.OUT/'fast'/'per_seed.csv'
    assert path.stat().st_mtime<file.stat().st_mtime and receipt['protocol']==p.sha(trial.PLAN)
    assert receipt['script']==p.sha(__file__) and receipt['base']==p.sha(base.frozen)
    assert p.read(trial.OUT/'summary.json')['csv_sha256']==p.sha(file)
    _,x,y,_,_=base.training()
    fitted=base.model(x,y)
    cases=sum(plan['maps'].values(),[])
    values=base.aggregate([file],cases,6)
    policy=receipt['winner']['policy']
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    costs=[]
    picks=[]
    with np.load(trial.DATA) as data:
        for case in cases:
            points=data[case['id']]
            times=[]
            for _ in range(5):
                start=time.perf_counter()
                pick=route(points,fitted,policy)
                times.append(time.perf_counter()-start)
            costs.append(float(np.median(times)) if len(set(policy[:4]+policy[5:]))>1 else 0.)
            picks.append(pick)
    a=values[np.arange(len(cases)),picks].copy()
    a[:,0]+=costs
    draws=p.base.bootstrap(cases,plan)
    contrasts={cid:trial.compare(a,values[:,i],draws,plan['pair_gates']) for i,cid in enumerate(ids)}
    result=dict(policy=policy,seconds=float(a[:,0].mean()),picks=picks,costs=costs,vs_fixed=contrasts,
                supported=all(v['ci95'][0]>0 and v['fast_guards'] for v in contrasts.values()))
    p.write(out/'summary.json',result)
    print(contrasts)


if __name__=='__main__':
    {'evolve':evolve,'test':test}[sys.argv[1]]()
