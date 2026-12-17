"""Load legacy dependencies before making the session credential available to 6C."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
def main():
    key=os.environ.pop('DEEPSEEK_API_KEY','')
    import stage6night as night
    if not key:raise RuntimeError('Missing session credential')
    if '--check-only' in sys.argv:
        print('Offline import check passed')
        return
    if list((night.out/'api').glob('*.pending')):
        raise RuntimeError('Resolve the previous marker before starting')
    assert night.digest(night.here/'stage6night.py')==night.read(night.out/'ready.json')['sha']
    os.environ['DEEPSEEK_API_KEY']=key
    try:night.pipeline()
    except InterruptedError:
        night.log('paused');sys.exit(75)
    except Exception as exc:
        night.log('error',reason=type(exc).__name__);raise
    finally:os.environ.pop('DEEPSEEK_API_KEY',None)
if __name__=='__main__':main()
