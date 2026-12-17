# EFP_Fig3 / r1：生成与真值核查

**范围与状态（2026-12-16）**：依据项目任务书、r1 接口及冻结协议。核对源代码；主控编译并生成开发样本；本分支只执行语法检查、参考资料读取及小样本独立复算。以下数值限于 smoke 批次 20261216-005505-d47d99，不是正式样本结论，不代表论文原始样本。项目根目录 F:/Research/01_Projects/EFP_Fig3。

## 1. 原文与实施假设

已核对本地 [论文](../refs/1712.07124v2.pdf) 首页 arXiv:1712.07124v2、3 Apr 2018；[在线条目](https://arxiv.org/abs/1712.07124v2)。以下页码均为印刷页。§5.2（p.28）明确 13 TeV、PYTHIA 8.226、默认 tune 与 shower、强子化与 MPI、400 GeV 部分子切选、三种过程、非中微子末态先去质量再聚类、FastJet 3.3.0 anti-kt、R=0.8。表 5（p.29）指定 kt 轴与角指数 1；图 3（p.31）对应质量、τ₂、τ₂₁ 三行。

- **选择顺序假设**：从全部聚类结果取最高矢量横动量，再要求 |y| < 1.7 且 500 ≤ pT ≤ 550 GeV；不回退到次高喷注。不按衰变角、质量、真值匹配、组分动量、探测器可见性或速度再筛选。
- **质量分母冲突**：按任务书 §1 原文优先及 [冻结协议](../protocol.md) R1-M。式 (2.4)（p.9）定义 §§5–6 的 pT,J ≡ S = Σ pTi；式 (2.7)（p.11）明确 scalar。生成器分别交付原始质量和矢量 pT；下游用组分另算 S，回归 m/S。若按任务书 §4 的矢量分母则数值不小于 m/S，尤其影响宽喷注。原分析代码未核实，区分本文记号与作者实际实现。
- **过程卡依据**：作者后续 [EventGeneration 源码 L452–470](https://github.com/pkomiske/EventGeneration/blob/99d600ff90f4358f99d67b60c332cd8b3f0b1ca5/src/EventGenerator.cc#L452-L470) 与这里三个过程和 W 衰变开关一致，不等同于取得图 3 原卡。核查 [EnergyFlow 可观测量](https://github.com/thaler-lab/EnergyFlow/blob/7c9e3309ac420a00eeb00702e4078434a400fca0/src/energyflow/obs.py) 与 [示例](https://github.com/thaler-lab/EnergyFlow/tree/7c9e3309ac420a00eeb00702e4078434a400fca0/examples)：未在这些文件中找到本图 τ 实现；efp_example 与 efn_regression_example 均用 qg_jets，不能替代本任务。

## 2. PYTHIA 8.226：开关、运动学与审核

以下源码定位相对 env/build/releases-pythia8226，XML 相对其 share/Pythia8/xmldoc。源码包地址及哈希见 [构建脚本](../env/build.py)。[生成器](../src/generate.cc) 的 check_settings、check_hard、check_decays 是断言，不是额外事例筛选；发现不符即整片失败。

|生成卡|允许的硬过程码|本地注册与实现位置|
|---|---|---|
|[QCD](../configs/qcd.cmnd) HardQCD:all|111–116、121–124（含 c、b 对，不含另设开关的 2→3）|src/ProcessContainer.cc:1308–1355；include/Pythia8/SigmaQCD.h:200–372,414,456|
|[WW](../configs/w.cmnd) WeakDoubleBoson:ffbar2WW|233|src/ProcessContainer.cc:1480–1483；include/Pythia8/SigmaEW.h:759–763|
|[ttbar](../configs/top.cmnd) Top:gg2ttbar、Top:qqbar2ttbar|601、602；不用含单顶的 Top:all|src/ProcessContainer.cc:1651–1674|

**衰变**：ParticleData.xml:178–184,298–309 给出顶默认衰变 t→W⁺d/s/b（不强制只取 b）及 W 的六个双夸克、三个轻子道。24:onMode = off 后 24:onIfAny = 1 2 3 4 5；src/ParticleData.cc:1461–1516 对绝对粒子号匹配并设 onMode=1，非只开正电荷；src/ResonanceDecays.cc:77–90,119–139 负电荷共轭并写母子关系。初始化检查六个模式；逐个成功信号事例在 process 核对各一个 W⁺ 与 W⁻，子代电荷与味道，顶样本还核对两条 t→Wq 链。日志保留首个硬过程与 DECAY 行。强子后续衰变仍可产生中微子。

**400 GeV**：PhaseSpaceCuts.xml:49–65；src/PhaseSpace.cc:162,2047–2052,1084,1232–1240 将 pTHatMin 用于 2→2 的 z=cosθ 区间，|z|≤√(1−400²/p*²)，p* 为硬散射质心系动量。src/PhaseSpace.cc:2125–2146,2187–2199 在矩阵元无质量外腿补上质量后更新 p*=√[(ŝ−m₃²−m₄²)²−4m₃²m₄²]/(2√ŝ)，输出 pTHat=p* sinθ；src/ProcessContainer.cc:915–921,978 写入 Info。111–116 继承 include/Pythia8/SigmaProcess.h:202–203 的零 idMass，切选时用 √ŝ sinθ/2；121–124、601–602 及 233 用相应质量（SigmaQCD.h:416–417,458–459；SigmaEW.h:762–763）。校验切选变量 ≥400−1e−8 GeV，记录 min_cut_pt_GeV、min_pTHat_GeV 和补质量后 below_400 次数。后者不触发二次筛选。末态粒子无此阈值。

**权重**：Tune:pp=14、Tune:ee=7（Tunes.xml:272,205），实际值也见各片初始化日志。为保障单位权重，明确使用非默认 PhaseSpace:increaseMaximum=on 及 showViolation=on。PhaseSpaceCuts.xml:234–258、src/ProcessContainer.cc:296–305、src/PhaseSpace.cc:1123–1143 表明默认关闭时超越拒绝抽样包络可产生 >1 权重；打开则提高后续上界。早期事件可能相对过重，应审核上界变化日志；恢复从整片起点重放，不单恢复随机数状态。每次成功 next() 要求 Info::weight()==1，不重加权、不丢弃超重事例。

## 3. 组分与真值

- src/generate.cc:152–178：取 isFinal()（Event.h:150，status > 0），只移除 ±12、±14、±16。精确零 pT 无方向，计数后跳过；非有限输入计数并中止。y=½log[(E+pz)/(E−pz)] 先用原四矢量，光锥消差时调用 Particle::y() 的 mT 表达式并计数（src/Event.cc:52–55）。FastJet src/PseudoJet.cc:365–375 的 PtYPhiM(pt,y,phi,0) 按 p±=pt exp(±y) 重建，等价于 pz=pt sinh y、E=pt cosh y。保存 φ∈[−π,π)。
- src/generate.cc:212–241,316–332：anti-kt E_scheme；所有组分四矢量用 long double 累加，核对矢量 pT。仅当负 m² 的绝对值和非负二体和 Σᵢ<ⱼ 4pTi pTj[sinh²(Δy/2)+sin²(Δφ/2)] 均 ≤64 ε64 E² 时修正为零并计数，其余中止。
- env/build/fjcontrib-1.045/Nsubjettiness/VERSION=2.2.5。AxesDefinition.hh:232–245,395–405：KT_Axes 使用 exclusive_jets_up_to(N)、kt_algorithm、E_scheme、Best、NO_REFINING；env/build/fastjet-3.3.0/src/JetDefinition.cc:40 给出轴半径 1000，不是喷注半径 0.8。Njettiness.cc:58–71 在粒子数 ≤N 时返回 0。无 OnePass、WTA 或最小化。
- Nsubjettiness.cc:35–38、MeasureDefinition.hh:236–243,400–404、MeasureDefinition.cc:218–220,238–239、FastJet src/PseudoJet.cc:395–400：UnnormalizedMeasure(1) 采用 pt_R 与快度、周期方位角。src/generate.cc:185–208 用库值除 S；再取 currentAxes，独立用 hypot、折返角差和长双精度求和验证 ΣᵢpTi minₐΔRᵢₐ/S。容差 1e−10 + 1e−8|参考值|；最大差记入 CHECK。τ₁=0 仅计数，不删 jet；比值掩码与直接回归由分析端处理。
- **归一化假设**：表 5 没给 d₀。[54 式 (2.2)](https://ar5iv.labs.arxiv.org/html/1011.2268#S2.E2) 和 [55 式 (2.2)](https://ar5iv.labs.arxiv.org/html/1108.2701#S2.E2) 的原始定义给 d₀=S R₀^β；不证明作者在图 3 使用该约定。依任务书未查明时采用 d₀=S。若改用 R₀=0.8，则 τ₁、τ₂ 与对应线性预测及绝对误差均乘 1.25，τ₂₁ 不变；相关系数不变，固定箱计数可能改变。不据结果反选定义。

## 4. 输入输出与复算

项目根目录运行。构建与生成归主控；生成命令为 env/build/generate.exe CARD SEED COUNT OUTPUT [K]。种子 1–900000000，分片调度见 [运行配置](../configs/run.json)。OUTPUT 必须为全新临时路径；每片仅成功退出且校验通过后由主控提交。attempt 是本片第几次调用 next()（从 1 开始，<10⁹），全局 ID=seed×10⁹+attempt。连续 10 次外层失败中止。成功仅一行 CUTFLOW JSON；码计数、衰变对计数和粒子移除数覆盖成功生成的所有事例，质量修正和零 τ₁ 仅覆盖入选喷注。

|流|小端无填充，Python struct 记法|内容|
|---|---|---|
|OUTPUT|每条 <qi7d，随后 M 条 <3d|attempt、M、权重、矢量 pT、y、φ、质量、τ₁、τ₂；组分 pT、y、φ。动量及质量 GeV，φ 弧度|
|OUTPUT.audit|前 K 条入选，各 <qi，随后 N 条 <idddd|attempt、N；原始全部末态 PID、px、py、pz、E（GeV，含中微子）。无全局头，无种子字段，需关联同片回执。K=0 不写；本次 K=1|

主控 [链接日志](../logs/link2.log) 和 [解析测试日志](../logs/generator_test2.log)：MinGW GCC 15.2.0、C++14；可执行文件 SHA-256 9e50b63e39707b3a2312ecb210a38125ada13972436e13227abcb0ae6d2d16ea。单粒子、等权双粒子跨 ±π、等权双粒子分离于 y、非对称三粒子及其乱序、七倍缩放、共线分裂共 7 个解析例通过，库与直接求和最大绝对差 2.22045e−16。三粒子 φ=(−0.1,0.1,0.5)，y=0；先合并最近两粒子，τ₂=0.2/3；总轴 α=atan2(sin 0.5,2cos 0.1+cos 0.5)，τ₁=(α+0.5)/3。复算命令：

~~~powershell
. ./env/local.ps1
& ./env/build/generate.exe --self-test
& $py tests/test_truth.py
~~~

[独立测试](../tests/test_truth.py) 用 NumPy 全对距离、逐次独占 kt 合并与独立二体质量式，未调用 FastJet。对每类首条 audit 核对移除中微子后的原 y、pT、φ 与保存组分一一可匹配；不代替正式样本全事件 anti-kt 复核。时间 2026-12-16T00:56:15.186 至 00:56:16.621（−05:00），Python 3.12.14、NumPy 1.26.4，退出码 0，无 stderr；只读，结果见下表。输入及日志哈希逐片核对归档于 runs/smoke/state/generation/{qcd,w,top}/0000.json；生成开始 00:55:07，全部结束于 00:55:14，各片 exit=0。

## 5. 观测与局限

|开发类、种子与日志|生成成功 / 过 y / 入选|最小 pTHat / 切选量 (GeV)|通过两侧衰变检查|质量 p10 / p50 / p90 (GeV)|独立最大绝对差 m (GeV) / τ₁ / τ₂|
|---|---:|---:|---:|---|---|
|[QCD 102100001](../logs/20261216-005505-d47d99/smoke/qcd-0000.log)|635 / 556 / 100|400.375820 / 400.375917|不适用|37.923 / 74.387 / 139.207|2.85e−12 / 6.38e−16 / 7.22e−16|
|[W 307100001](../logs/20261216-005505-d47d99/smoke/w-0000.log)|648 / 566 / 100|400.029990 / 400.029990|648|75.177 / 84.780 / 98.519|9.09e−13 / 4.16e−16 / 5.19e−16|
|[Top 601100001](../logs/20261216-005505-d47d99/smoke/top-0000.log)|674 / 628 / 100|400.347338 / 400.347338|674|93.585 / 165.958 / 186.144|5.26e−13 / 3.33e−16 / 4.51e−16|

实际 QCD 码及次数 111:168、112:9、113:343、114:112、115:1、122:1、124:1；W 为 233:648；Top 为 601:520、602:154。移除中微子 328 / 331 / 1066；外层 next_failed、零 pT、非有限输入、光锥回退、质量修正、零 τ₁、below_400 均为 0。逐 jet 权重均为 1。开发样本质量分位数仅作谱形检查，不加质量窗，不能推断正式回归表现。

**警告留痕**：三个日志均有 StringFragmentation 结点收敛警告。W 另有 2 次能动量近似守恒警告和 1 次衰变角权重超过 1 警告（不是 Info::weight 非单位）。Top 曾有 1 次碎裂失败并由 PYTHIA 内部重试（src/Pythia.cc:1702,1788–1792），与外层 next_failed=0 不矛盾。主控 [首次链接](../logs/link1.log) 读取到尚未写完的源文件，编译失败，完整写入后 link2 成功。本分支首次写入请求在宿主解析阶段失败，确认无文件后分段写入；初次 g++ -fsyntax-only 因 PowerShell 把带点版本的 -I 参数拆分导致找不到头文件，改用完整引号和构建脚本同一组宏后退出 0。读取带控制符的公式文本被工具视为二进制，改从原 PDF 用 PyMuPDF 读取。未因故障变更物理定义。

**待验证**：后续样本的超界、生成警告、切选统计、质量谱及独立全事件复核以对应正式回执为准。原研究生成卡、完整图 3 代码、τ 归一化及筛选顺序仍有不确定性。
