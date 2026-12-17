from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
import sys,csv,json
dest=Path(sys.argv[1]);root=dest.parent
folder=root/'20261217_阶段8B导师汇报';folder.mkdir(exist_ok=True)
d=Document();s=d.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7);s.left_margin=s.right_margin=Cm(2.2);s.top_margin=Cm(2.15);s.bottom_margin=Cm(2.1)
navy='143451';teal='006B65';ink='263B4C'
def run(p,t,size=11,b=False,color=ink):
 r=p.add_run(t);r.font.name='Times New Roman';r._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑');r.font.size=Pt(size);r.bold=b;r.font.color.rgb=RGBColor.from_string(color)
def para(t,size=11,b=False,color=ink,top=0,after=6):
 p=d.add_paragraph();p.paragraph_format.line_spacing=1.1;f=p.paragraph_format;f.line_spacing=1.1;p._p.get_or_add_pPr().append(O("w:snapToGrid"));p._p.pPr[-1].set(qn("w:val"),"0");f.space_before=Pt(top);f.space_after=Pt(after);run(p,t,size,b,color)
def title(i,t):
 if i>1:d.add_page_break()
 para('0'+str(i)+'   /   03        '+['阶段结论','研究历程','机制与计划','复验与交接'][i-1],10,True,teal)
 para(t,20,True,navy,0,10)
def sub(t):para(t,13,True,teal,8,4)
def note(t):para(t,9,False,'4B6576',4,4)
def tab(rows,widths):
 tb=d.add_table(rows=0,cols=len(widths));tb.autofit=False
 for col,w in zip(tb.columns,widths):col.width=Cm(w)
 for i,row in enumerate(rows):
  for j,(cell,txt) in enumerate(zip(tb.add_row().cells,row)):
   cell.width=Cm(widths[j]);sh=O('w:shd');sh.set(qn('w:fill'),navy if not i else ('E6F3F2' if i%2 else 'F2F6F8'));cell._tc.get_or_add_tcPr().append(sh)
   p=cell.paragraphs[0];p.paragraph_format.space_before=Pt(4);p.paragraph_format.space_after=Pt(4);p.paragraph_format.line_spacing=1.1;run(p,txt,10,not i,'FFFFFF' if not i else ink)

run(s.header.paragraphs[0],'RoCo 扩展研究                                              阶段 8B 研究进展     2026 年 12 月 17 日',9,True,teal)
p=s.footer.paragraphs[0];run(p,'旅行商问题（TSP）     /     预试跑角色路由与多目标进化                                                 ',9,False,navy);field=O('w:fldSimple');field.set(qn('w:instr'),'PAGE');p._p.append(field)
title(1,'面向预试跑角色路由的多目标启发式算法进化')
para('在相同的 1.25 秒求解预算下，新算法 M 比原有强算法平均缩短路线 0.2085%。让多种算法先试跑再择优，尚未取得超过单独运行 M 的稳定收益。',12,True,navy)
sub('一项新算法，两个需要分开回答的问题')
para('旅行商问题要求从起点出发，访问每座城市一次后返回起点，路线越短越好。前期实验发现，把 M 加入算法池后，系统给出的路线更短。为了判断改善来自哪里，本轮增加了让 M 独自使用全部时间的对照。')
para('R0 是原有的单算法强参照。C8 是原有路由系统，会让几种算法短暂试跑，再把剩余时间交给表现最好的算法。C8M 在相同总时间内加入 M 参与试跑。')
sub('表 1    126 张新地图上的配对结果')
tab([['比较（前者相对后者）','平均缩短率','95% 置信区间','判断'],['M 对 R0','+0.2085%','[+0.1248%, +0.2923%]','达到实用门槛'],['M 对 C8','+0.1188%','[+0.0417%, +0.1929%]','达到实用门槛'],['C8M 对 C8','+0.0954%','[+0.0552%, +0.1351%]','有改善，未达门槛'],['C8M 对 M','−0.0255%','[−0.0865%, +0.0387%]','未确认额外收益']],[4.2,2.7,5.1,4.6])
note('正值表示路线更短。预设实用门槛要求平均缩短至少 0.10%，区间下界大于零，且三个随机种子的平均改善均为正。确认互补还要求 C8M 同时超过 C8 和 M。')
sub('结论有多稳？')
para('M 在 126 张地图中的 82 张上胜过 R0。去掉改善最大的 5 张后，平均仍缩短 0.1507%。相比之下，C8M 对 M 的区间跨过零，现有证据也不足以断言路由一定有害。')
note('主实验覆盖 200、400、600 城市和 7 种地图分布，每种组合 6 张图。四种方案各跑 3 个相同的随机种子，共 1,512 次。每图先对三次路线长度取均值，再算（1 − 测试长度 ÷ 参照长度）× 100%，最后对地图取平均。按规模和分布分层，对配对地图重采样 10,000 次估计区间。')
title(2,'从复现 RoCo 到让算法先试跑再选择')
sub('起点    大模型生成的规则能改善路线吗？')
para('复现 RoCo 时，大语言模型负责设计选边规则，蚁群算法负责用这些规则构造路线。本地蚁群算法原本表现就较好，生成规则带来的提升有限。我们随后研究能否让不同规则各自发挥长处。')
sub('早期探索    不同任务是否需要不同算法？')
para('我们用旅行商、车辆配送和定向越野等任务考察专精与泛化。擅长某类任务的候选往往在其他任务上也表现较好，分工难以稳定复现。随后尝试兼顾平均表现与最差任务，以及同时优化路线质量和耗时，仍难得到稳定的两端优势。')
para('为减少任务差异带来的干扰，后续集中研究旅行商问题，改变城市数量与分布，分别检查路线构造、近邻选点和局部精修的作用。')
sub('阶段 5 至 6    从看地图选算法，到看试跑结果选算法')
para('同一批算法在不同地图上的排名会变化。仅靠城市分布和规模，很难提前猜准赢家。于是让 3 至 4 个候选各试跑 100 或 150 毫秒，胜者接着跑。试跑也占用总预算。C8 在合并的 252 张图上比 R0 平均缩短 0.0860%，仍低于 0.10% 的门槛。')
sub('阶段 7 至 8A    把试跑表现反馈给下一代搜索')
para('借鉴 m-EoH 的多目标选择与 EoH-S 的算法集合思路，我们让大模型在限定的规则组合中提出方案。每个候选既要单独求解，也要加入 C8 测净收益。搜索程序据此选择下一代的父算法，正式求解时无需调用大模型。')
tab([['阶段 7 搜索方式','单目标','Pareto 双目标','本地 m-EoH 变体'],['相对 C8 平均缩短率','+0.0471%','+0.0015%','+0.0770%']],[5.1,3,4,4.5])
note('三组共提出 81 个方案，用 42 张开发图筛选、84 张新图验证。m-EoH 组相对单目标组的改善为 0.0294%，95% 区间为 [−0.0046%, +0.0632%]，尚不能确认搜索方法有稳定优势。')
para('m-EoH 组产出了 M。加入 M 后，C8 在阶段 7 和 8A 分别改善 0.1645% 和 0.1426%。这两次比较都没有回答直接运行 M 会怎样，因此阶段 8B 专门补上了这项对照。')
title(3,'哪些改动值得保留，下一步怎样验证？')
sub('规模不同，试跑的价值可能不同')
tab([['平均路线缩短率','200 城市','400 城市','600 城市'],['M 对 R0','−0.0053%','+0.2226%','+0.4082%'],['C8M 对 M','+0.1060%','−0.0018%','−0.1806%']],[5.2,3.8,3.8,3.8])
para('在 200 城市组，试跑后选择算法的平均成绩更好。到了 600 城市组，直接把时间交给 M 更有利。一种可能是大图上试跑占用了后续精修需要的时间。分组结果只能提出这个假设，还不能据此确定切换规模。',11,False,ink,6)
sub('拆开 M 后，哪些变化最影响路线质量？')
para('M 每两轮交替使用两种路线构造规则，并根据附近城市的密集程度调整选点。另取 42 张地图，每次改变一个部件，比较 8 个版本，共运行 1,008 次。')
para('去掉密度调整后，完整 M 比简化版平均缩短 0.3290%。仅保留 split3 构造规则时，完整 M 仅领先 0.0202%，区间跨零。值得优先验证更简单的版本能否保留效果。')
para('将精修减到一轮后，完整 M 领先 1.5171%。精修对整体表现很重要，但 R0 同样使用精修，无法单凭这项结果解释 M 为什么领先 R0。以上比较未经多重检验校正，仅用于选择后续实验。')
sub('后续计划与进展记录')
para('8C    冻结 M 和使用相同密度设置的 split3 简化版，在新图上与 R0、C8M 配对比较，增加 800 和 1,000 城市组。记录试跑耗时与剩余精修轮数，检验规模差异。')
para('8D    更换搜索种子，在相同生成和评估预算下重复三组搜索。先冻结各组提名，再用独立地图比较，判断双目标方法能否反复找到强候选。')
tab([['阶段与日期','新增证据与结论','下一步决定'],['8C    ____ / ____','\n',''],['8D    ____ / ____','\n','']],[4,8,4.6])
note('复核索引    20261217_阶段8B独立质量与互补消融 / main.csv、ablation.csv。\nM 对应 s1_meoh_2_0，R0 对应 r2_quality_only_0_2。')
d.save(folder/'RoCo阶段8B研究进展.docx')

