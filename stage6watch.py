import os,sys,http.client,json,time,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parent/'实验数据存放（标记时间内容）'/'20261216_阶段6CDE夜间进化'
out.mkdir(exist_ok=True)
def check():
    con=http.client.HTTPSConnection('api.deepseek.com',timeout=20)
    con.request('GET','/models',headers={'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY']})
    r=con.getresponse()
    status={'http':r.status,'models':[a['id'] for a in json.loads(r.read()).get('data',[])] if r.status==200 else [],'pid':os.getpid()}
    con.close()
    (out/'connection.json').write_text(json.dumps(status))
    print(status,flush=True)
    return r.status==200
if __name__=='__main__':
    if not check():sys.exit(1)
    src=out.parent/'20261216_阶段6B角色池与等预算选择'
    while time.strftime('%Y%m%d%H%M')<'202612160630':
        if (out/'STOP').exists():break
        if (out/'ready.json').exists() and json.loads((src/'state.json').read_text())['status']=='completed':
            import hashlib
            script=here/'stage6night.py'
            assert hashlib.sha256(script.read_bytes()).hexdigest()==json.loads((out/'ready.json').read_text())['sha']
            result=subprocess.run([sys.executable,'-u',str(script)],cwd=here)
            print('exit',result.returncode,flush=True)
            if result.returncode!=75:sys.exit(result.returncode)
        time.sleep(20)
