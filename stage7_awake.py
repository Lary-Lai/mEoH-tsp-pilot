import ctypes,time,os,sys
from pathlib import Path
p=Path(sys.argv[1])
s=ctypes.windll.kernel32
try:
    while time.time()<float(sys.argv[2]) and not (p/'summary.json').exists() and not (p/'STOP').exists():
        import json
        state=json.loads((p/'state.json').read_text(encoding='utf8'))
        if state['stage'] in ('error','paused','completed'):break
        s.SetThreadExecutionState(0x80000001)
        time.sleep(30)
finally:s.SetThreadExecutionState(0x80000000)
