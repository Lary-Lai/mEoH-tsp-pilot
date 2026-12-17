from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
import sys,csv,json
dest=Path(sys.argv[1]);root=dest.parent
folder=root/'20261216_阶段6总结';folder.mkdir(exist_ok=True)
d=Document();s=d.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7);s.left_margin=s.right_margin=Cm(2.2);s.top_margin=Cm(2.15);s.bottom_margin=Cm(2.1)
navy='143451';teal='006B65';ink='263B4C'
def run(p,t,size=11,b=False,color=ink):
 r=p.add_run(t);r.font.name='Calibri';r._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑');r.font.size=Pt(size);r.bold=b;r.font.color.rgb=RGBColor.from_string(color)
def para(t,size=11,b=False,color=ink,top=0,after=6):
 p=d.add_paragraph();f=p.paragraph_format;f.line_spacing=1.32;f.space_before=Pt(top);f.space_after=Pt(after);run(p,t,size,b,color)
def title(i,t):
 if i>1:d.add_page_break()
 para('0'+str(i)+'   /   04        '+['阶段结论','搜索实验','路由实验','复验与交接'][i-1],10,True,teal)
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
run(s.header.paragraphs[0],'RoCo   /   多任务 EoH 扩展研究                                      TSP   ·   2026 年 12 月 16 日',9,True,teal)
p=s.footer.paragraphs[0];run(p,'阶段 6 实验总结     /     算法生成与角色路由                                              ',9,False,navy);field=O('w:fldSimple');field.set(qn('w:instr'),'PAGE');p._p.append(field)
title(1,'同样的求解时间，怎样选出更好的算法？')
para('我们让几个候选算法先在同一张地图上短跑，再把剩余时间交给路线最短的候选。四批实验合并后，这套方案 C8 比固定强算法平均缩短路线 0.0860%，比原三角色路由缩短 0.0963%。',12,True,navy)
sub('研究问题')
para('本阶段在 RoCo 复现基础上扩展了启发式算法进化（EoH）实验。我们研究旅行商问题（TSP），要求走遍所有城市并回到起点。算法生成负责提供不同的走法，角色路由负责决定每张地图用哪一种。')
para('第一问是同时追求独立质量和组合贡献，能否比只追求质量找到更好的算法。第二问是已有算法各有所长时，能否在求解之前或刚开始时选对算法。两个问题需要分别验证。')
sub('四批实测合并结果')
tab([['参照','C8 平均缩短','95% 区间','胜 / 平 / 负'],['固定强算法 R0','0.0860%','[0.0408%, 0.1320%]','139 / 6 / 107'],['原三角色路由','0.0963%','[0.0489%, 0.1439%]','124 / 9 / 119']],[4,3.5,5.4,3.7])
note('共 252 张不重复地图，每图 3 个配对种子，三个方案合计 2,268 条记录。正值表示路线更短。')
sub('结论如何用于下一阶段')
para('两个区间的下界都大于零，说明在本批地图上平均有收益。两项均值都低于原定的 0.10% 实用门槛，所以保留原验收未通过的结果。C8 已冻结，供后续实验作固定对照。')
para('现有 C8 混合使用单目标和双目标搜索产生的候选。它的成绩不能证明双目标 EoH 优于单目标 EoH。下一阶段将固定路由规则，单独比较生成方法。')
note('数据来源  ·  6H-G3 联合分析与冻结报告、maps.csv、subgroups.csv。历史合并分析不替代新的独立确认。')
title(2,'6A—6F  单独跑得好，加入组合就有用吗？')
sub('6A—6B  先用已有算法检验评分')
para('我们从 split 算法出发，在 radius 和 bridge 之间选一名搭档。bridge 单独求解更强，radius 加入后组合成绩略好。两组直接比较仅相差 0.0430%，95% 区间跨零，无法确定谁更好。')
para('把候选池扩大到 15 个后，只看质量、只看互补收益和同时看两项的三种选择方法都选中了相同组合。它在 168 张新图上比旧路由缩短 1.9804%，但三种选法之间没有差异。')
sub('6C—6E  在相同预算下重新进化候选')
para('DeepSeek 从限定的构造、近邻和精修操作中组合子代。三组各用 3 个搜索种子，每个种子运行 3 代，每代提出 3 个方案，共 81 个提案。搜索使用 42 张开发图，冻结后在 84 张新图上复验。')
tab([['搜索方式','相对旧路由 G4','相对单目标搜索'],['只追求独立质量','+5.4906%','参照'],['Pareto 双目标搜索','+5.3417%','−0.1623%'],['m-EoH 项目适配版','+5.0916%','−0.4275%']],[6.6,4.9,5.1])
note('本地 m-EoH 采用项目中的种群和结构适配器。此处结论限于本次受限搜索空间与预算。')
sub('6F  把精修的作用与组合贡献分开')
para('在 84 张新图上，从不精修到精修一轮，路线缩短 6.8540%。从一轮增加到三轮又缩短 3.9712%。固定精修后，优化初始构造相对普通近邻改善 0.3899%。各项分母不同，不能相加。')
para('另用 126 张图检验第三名搭档。按独立质量选人，组合平均改善 0.0985%。按互补性选人，只改善 0.0260%。后者比前者落后 0.0741%，因此转向检查路由器能否识别算法的优势。')
note('数据来源  ·  阶段 6A、6B 报告，6CDE 夜间实验报告，6F-B、6F-C 独立验证。')
title(3,'6G—6H  让算法先在目标地图上试跑')
sub('6G  不同算法的优势能否重复出现')
para('在 126 张独立地图上，如果事后按每张图的成绩选赢家，路线比固定使用 R0 短 0.3506%。用同图两个种子的成绩选算法，再换第三个种子验证，仍缩短 0.2354%。这表明分工有一定稳定性，但两种做法都需要预先取得成绩。')
para('只按规模和预测地图类型选算法，收益降到 0.0169%。即使直接提供真实类型，平均收益也只有 0.0159%。同一类地图内部仍有差异。')
sub('6H-A 至 C  从看地图转向看求解成绩')
para('增加局部密度、孤立程度等信息后，44 维特征模型在历史交叉验证中比固定算法退化 0.0141%。提高切换门槛后退化 0.0319%。于是我们让候选直接试跑，以实际产生的路线长度选人。')
tab([['C8 冻结配置','参与角色','每名试跑上限','满额试跑后余时¹'],['TSP200','R0、R1、R2、R3','150 ms','650 ms'],['TSP400','R0、R2、R3','150 ms','800 ms'],['TSP600','R0、R1、R2、R3','100 ms','850 ms']],[3.6,5,3.7,4.3])
note('¹ 以 1,250 ms 减去各候选试跑配额。C8 共享距离和近邻数据，按上一轮耗时决定是否再跑一轮。获胜者保留已有结果并续算，实际余时随运行变化。')
sub('6H-D 至 G2  分轮淘汰和预测能否继续改善')
para('动态路由先淘汰一部分候选，再给前两名追加时间。6H-F 中，TSP600 有 54/84 场至少一名候选没有在首轮出解。G2 把该规模首轮延长至 100 ms，并用岭回归预测潜力。新图上全部规模的全员出解率从 88.89% 升至 99.21%。')
para('出解率提高后，新方案仍比 C8 平均落后 0.0506%，差异区间跨零。保留较简单的 C8，暂不增加预测环节。')
note('数据来源  ·  6G-B、6H-A/B、6H-C4 至 C8、6H-D 至 F、6H-G0 至 G2。')
title(4,'6H-G3  哪些结论可以带入阶段 7？')
sub('四批数据使用相同的固定配置')
tab([['批次','地图数','相对固定 R0','相对原三角色路由'],['6H-C8','84','+0.1233%','+0.0890%'],['6H-E','42','+0.0645%','+0.1633%'],['6H-F','84','+0.0334%','+0.0963%'],['6H-G2C','42','+0.1383%','+0.0436%'],['合并','252','+0.0860%','+0.0963%']],[3.6,2.9,4.7,5.4])
para('每张图先平均三个种子的路线长度。缩短率 = 100% ×（1 − C8 平均长度 ÷ 参照平均长度）。各图等权，按批次、规模和分布分层重采样两万次计算区间。',top=6)
sub('平均有收益，不代表每张图都受益')
para('删除任一批实验后两项均值仍为正。但分别去掉收益最高的 13 张图后，两项改善只剩 0.0319% 和 0.0246%。相对原三角色路由的逐图改善中位数为零。')
para('按规模拆分，只有 TSP200 对两组参照的区间下界都为正。实际平均返回时间为 C8 1259.17 ms、R0 1259.50 ms、原路由 1259.41 ms。只接受预算内完成的解，末轮可能延迟返回。尚未检验速度等价性。')
sub('冻结角色与后续比较')
para('R0 和 R3 来自单目标搜索，编号分别为 r2_quality_only_0_2 和 r2_quality_only_2_0。R1 和 R2 来自 Pareto 搜索，编号分别为 r2_pareto_2_2 和 r1_pareto_2_0。')
para('阶段 7A 先回放历史候选，检查单独表现好与加入组合后有贡献能否区分。后续若开展在线搜索，需给各组同样的初始候选、地图和算力预算，并用未参加筛选的新地图验收。')
note('复核入口  ·  实验数据目录下的 20261216_阶段6HG3联合分析与冻结，含逐图数据、审计清单和 C8_reference_v1。')
d.save(folder/'RoCo阶段6实验总结.docx')
