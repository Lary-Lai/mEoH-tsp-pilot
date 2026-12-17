import sys,tempfile,os
sys.path.insert(0,'.')
import stage6night as h
from pathlib import Path
real=h.out
with tempfile.TemporaryDirectory() as td:
    root=Path(td);h.out=root/'out';h.out.mkdir()
    h.b.out=root/'b';h.b.out.mkdir()
    h.save(h.b.out/'state.json',dict(status='completed',passed=False))
    h.save(h.b.out/'freeze.json',dict(nominations={'quality':['split','radius','bridge']}))
    (h.b.out/'protocol.json').write_text('{}');(h.b.out/'comparisons.csv').write_text('dryrun')
    h.save(h.b.out/'protocol.json',{'hashes':{}})
    (h.b.out/'dev').mkdir()
    rng=h.np.random.default_rng(7)
    for k in h.b.maps_for('dev',2):
        for n in h.b.A:h.save(h.b.out/'dev'/f'{k}_0_{n}.json',{'length':float(rng.uniform(8,9))})
    for i,op in enumerate(h.roles):
        h.cfg['temp']=dict(base=op,alternate=op,period=2,rank=8,power=.35,width=16,mismatch=.4,passes=1,repair=1)
        v=h.solve('temp',h.g.generate(600,'cluster5',884371),1231,.23)
        assert len(set(v['route']))==600
    h.cfg.clear()
    class Dummy:
        status=200
        def __init__(self,*a,**kw):pass
        def request(self,*a,**kw):pass
        def connect(self):pass
        def getresponse(self):return self
        def read(self):return h.json.dumps({'choices':[{'message':{'content':h.json.dumps({'choice':int(rng.integers(10))})}}]}).encode()
        def close(self):pass
    h.http.client.HTTPSConnection=Dummy;os.environ['DEEPSEEK_API_KEY']='dryrun'
    def fake(stage,key,x,seed,policy,code,router_time=0):
        return dict(length=float(rng.uniform(8,9)),selected=h.b.A[policy[0][0]],events=[[.1,8.1]],elapsed=1.25,warnings=[],router_time=router_time)
    h.execute=fake
    h.pipeline()
    print(h.read(h.out/'state.json'),h.read(h.out/'summary.json')['calls'])
