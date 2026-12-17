import sys,time,json
from pathlib import Path
root=Path(sys.argv[1])
while True:
    state=json.loads((root/'state.json').read_text(encoding='utf8'))
    if state['stage']=='completed':break
    if state['stage'] in ['error','paused']:sys.exit(1)
    time.sleep(30)
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage7_router_verified import route,b
cases=[]
for mode in ['pareto0','pareto1','pareto2','meoh0','meoh1','meoh2']:
    for n in (200,400,600):
        result=route(b.np.random.default_rng(177+n).random((n,2)),mode,34567)
        assert any(t['a']==4 for t in result['trials'])
        cases.append(result)
b.save(root/'prototype_checks.json',cases)
