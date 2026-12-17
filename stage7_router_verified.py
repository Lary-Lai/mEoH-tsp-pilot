"""Local single-request Euclidean TSP router. No API required."""
import sys,argparse,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage7b_verified as b
np=b.np
def route(points,mode='C8',seed=1234):
    x=np.asarray(points,dtype=float)
    if x.shape not in [(200,2),(400,2),(600,2)] or not np.isfinite(x).all() or len(np.unique(x,axis=0))!=len(x):raise ValueError('Expected 200, 400 or 600 distinct finite XY pairs')
    pool={'C8':None,'Q':b.bank['r2_pareto_2_1'],'C':b.bank['r2_pareto_1_2']}
    p=b.out/'E_freeze.json'
    if p.exists():pool.update({k:v['rule'] for k,v in b.read(p)['nominations'].items()})
    if mode not in pool:raise ValueError('Available: '+str(list(pool)))
    v=b.solve(x,seed,pool[mode]);b.r.verify(v,x,seed,'final')
    return dict(mode=mode,seed=seed,length=v['length'],tour=v['route'],winner=b.roles[v['winner']] if v['winner']<4 else mode,elapsed=v['elapsed'],last_improvement=v['events'][-1][0],trials=v['trials'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--output');p.add_argument('--mode',default='C8');p.add_argument('--seed',type=int,default=1234)
    a=p.parse_args();x=json.loads(Path(a.input).read_text(encoding='utf-8-sig')) if a.input else np.random.default_rng(727).random((200,2))
    result=route(x,a.mode,a.seed)
    if a.output:Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf8')
    else:print(json.dumps(result))
