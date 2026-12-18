import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8dc_run import p,b,arms
data=p.maps('C1',1,1651000000)
for i,(k,x) in enumerate(data.items()):
 for j in range(2):
  b.unit('C1',k,x,1660000000+(2*i+j)*30000,'M',None,arms['M'])
  b.status('C1_baseline',completed=2*i+j+1,total=42)
b.status('C1_baseline_done',completed=42,total=42)
