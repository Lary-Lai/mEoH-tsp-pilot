import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'/'20261215_TSP400_阶段5D独立分工'
r=json.loads((root/'summary.json').read_text())
lines=['# 阶段 5D｜相同时间预算下，按地图选择构造方法有用吗？','',
'本轮为零 API 的 TSP400 探索实验。每类 2 张筛选、3 张独立确认，每图 2 个种子。同图两组种子的运行顺序互为反向。四种算法均只统计 1.25 秒内完成的路线。density 沿用原构造和修复逻辑，关闭达标即停。其余三种在限时内重复换起点，每条路线最多精修 16 次。bridge 用单链接聚类的距离跳变估计簇数，优先合并最近的簇。','',
'## 确认集平均路径长度（越小越好）','','|地图|density|radius|split|bridge|筛选提名|种子 A 赢家|种子 B 赢家|','|---|---:|---:|---:|---:|---|---|---|']
for j,t in enumerate(['均匀','三簇','五簇','狭长','环形','平行走廊','强分离']):
 lines.append('|'+ '|'.join([t,*[f'{a[0]:.4f}' for a in r['by_type'][j]],r['picks'][j],*r['winners'][j]])+'|')
lines+=['','## 确认集达标情况','','|算法|平均长度|首次达标用时（毫秒，未达标计 1250）|达标次数 / 42|','|---|---:|---:|---:|']
for n,(l,t,h,e) in zip(r['names'],r['validation_mean']):
 lines.append(f'|{n}|{l:.4f}|{1000*t:.1f}|{h*42:.0f}|')
def ci(v):return '%.3f%%（95%% 区间 %.3f%% 至 %.3f%%）'%tuple(v)
lines+=['','## 判断','',f"按筛选集提名分配算法，相比确认集最佳固定算法 {r['best_fixed']}，平均路径缩短 "+ci(r['router'])+'。负值表示变长。',f"两组种子均复现的角色集合为 {sorted(set(r['stable']))}。分工验收"+('通过' if r['passed'] else '未通过')+'。','']
for k,n in [('classic','常规四类'),('extra','新增三类'),('all','全部七类')]:
 lines.extend([n+'地图上，radius 相对 density 的路径缩短 '+ci(r[k]['radius_vs_density'])+'，bridge 相对 split 的路径缩短 '+ci(r[k]['bridge_vs_split'])+'。',''])
lines+=['达标线为同图 SO_05 按旧协议偏移种子运行 60 轮的长度。首次达标用时是求解内部事件时间，未测实际提前退出。最迟完整返回为 %.3f 秒。'%r['max_elapsed'],'','以地图配对，在每种分布内重采样一万次，先合并同图种子。区间固定已选规则和参照，未校正多重比较。每类确认图仅三张，使用已知地图类别，未计分类成本。结果不能直接证明自动路由或双目标 EoH 有收益。']
(root/'阶段5D实验报告.md').write_text('\n'.join(lines),encoding='utf8')

