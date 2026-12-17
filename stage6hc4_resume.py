import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage6hc4 as run
original=run.save
def reliable(path,v):
    for i in range(12):
        try:return original(path,v)
        except PermissionError:
            if i==11:raise
            time.sleep(min(.05*2**i,2))
run.save=reliable
if __name__=='__main__':
    run.check()
    print('resume',time.strftime('%F %T'),len(list(run.raw.glob('*.json'))),flush=True)
    try:run.main()
    except BaseException as e:
        run.state('paused' if isinstance(e,InterruptedError) else 'error',reason=repr(e),completed=len(list(run.raw.glob('*.json'))));raise
