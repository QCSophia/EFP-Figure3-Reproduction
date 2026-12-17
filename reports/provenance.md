# EFP Figure 3｜原样本、代码与物理约定核查

EFP_Fig3 · 接口 r1 · 2026-12-16 · DSH 独立来源核查。范围仅限 Figure 3(a–i)。

**结论：未找到可认证的 Figure 3 原始粒子样本或配套回归脚本。** 能核实的是论文、EFP 软件和作者较晚的通用事件生成器。按任务书转独立再生成；不能称使用作者原样本。未下载任何数据集，未上传本地资料。没有检索命中不等于作者从未保存或发布。

**冻结前必须区分两个约定。** 论文把强子 EFP 的分母写成标量和，并在质量公式再次明确；任务书 §4 的质量真值却指定矢量和的模。另一个问题是 τ 是否除以 R。下文列出直接依据与仍需总控记录的决定；不根据测试结果反推。

## 1．输入与核查范围

- 依据：[任务书](<../refs/EFP_Figure3_DSH.md>)、[接口](<../configs/interface.md>)。工作目录为项目根。核查时在 `refs/`、`data/` 中按 npz/npy/h5/root/parquet/hepmc 扩展名查找，未见原样本。未全文检索机器或外部磁盘。
- [本地论文](<../refs/1712.07124v2.pdf>) 共 56 个 PDF 页面，3,309,702 字节；SHA-256 `ca522763c0da1105123ed136eb9229a3c3ebf26bcadb862c1bd000bb1c906ad3`。首页与 [arXiv 版本页](https://arxiv.org/abs/1712.07124v2)、[不带版本的 PDF 首页](https://arxiv.org/pdf/1712.07124) 均为 1712.07124v2，2018-04-03。校对的是版本标识，不是远端文件逐字节校验。
- PowerShell 项目根使用 `. ./env/local.ps1` 和 `& $py`。首次运行已启动 Python，但依赖未就绪，退出 1，`ModuleNotFoundError: No module named 'pymupdf'`。确认项目环境出现模块后，Python 3.12.14、PyMuPDF 2.2 / MuPDF 1.28.6 提取文本、外链与计算哈希均退出 0。未自行安装。以下页号为印刷页，PDF 页码另加 1。
- [取证快照](<../refs/sources.json>) 记录本地文件 SHA-256、排除样本的 DOI、版本、许可及示例文件元数据。只代表核查时点，不替代正式运行清单。复查正文：

~~~powershell
. ./env/local.ps1
@'
import pymupdf
with pymupdf.open('refs/1712.07124v2.pdf') as doc:
    for n in [1,6,7,8,9,10,11,12,24,26,27,29,30,31,32,34,51,54]:
        print(n, doc[n-1].get_text())
    print(sorted({a['uri'] for p in doc for a in p.get_links() if 'uri' in a}))
'@ | & $py -
~~~

## 2．论文、作者、仓库和公开档案

以下为当次 `web_fetch` 成功返回的页面或 API（HTTP 200），失败另列。查询名为论文题名、arXiv 号、DOI、作者加 Figure 3、regression、W/top/QCD jets 等。所有软件页只作静态核查。

| 入口 | 核查结果和界限 |
|---|---|
| [JHEP 04 (2018) 013](https://link.springer.com/article/10.1007/JHEP04%282018%29013)、[Crossref](https://api.crossref.org/works/10.1007/JHEP04%282018%29013)、[INSPIRE 1644358](https://inspirehep.net/api/literature/1644358) | DOI 和题名一致。Crossref 的期刊正式版许可为 CC BY 4.0；arXiv 版本页标注非独占分发许可。未见原样本附件链接。论文许可不等于数据或代码许可。 |
| [Komiske](https://pkomiske.com/publication/efps/)、[Metodiev](https://www.ericmetodiev.com/publication/energyflowpolynomials/)、[Thaler](https://jthaler.net/research/) | 文章条目分别导向 EFP 模块与文档、EnergyFlow 软件、论文和 DOI。没有找到标为 Figure 3 的事件或分析包。PDF 内相关链接为旧 EnergyFlow 主页及 [images 分支](https://api.github.com/repos/thaler-lab/EnergyFlow/contents?ref=images) 的图论示意图；未见 Zenodo、HEPData、Figshare 数据链接。 |
| [论文日期之前最近一次默认分支提交](https://api.github.com/repos/thaler-lab/EnergyFlow/commits?until=2018-04-03T23:59:59Z&per_page=1)、[当时目录树](https://api.github.com/repos/thaler-lab/EnergyFlow/git/trees/991f6ae4f8a46d085535953f319698285b7a3fb9?recursive=1) | 2018-03-29，`991f6ae4f8a46d085535953f319698285b7a3fb9`；[版本声明](https://raw.githubusercontent.com/thaler-lab/EnergyFlow/991f6ae4f8a46d085535953f319698285b7a3fb9/energyflow/__init__.py) 0.7.4，[许可文本](https://raw.githubusercontent.com/thaler-lab/EnergyFlow/991f6ae4f8a46d085535953f319698285b7a3fb9/LICENSE) GPLv3。[数据目录](https://api.github.com/repos/thaler-lab/EnergyFlow/contents/energyflow/data?ref=991f6ae4f8a46d085535953f319698285b7a3fb9) 仅图基文件；[教程](https://raw.githubusercontent.com/thaler-lab/EnergyFlow/991f6ae4f8a46d085535953f319698285b7a3fb9/EnergyFlow%20Demo.ipynb) 用 RAMBO 生成 10 个 50 粒子、100 GeV 事例。不是论文所用版本的证明。 |
| [原仓库地址](https://github.com/pkomiske/EnergyFlow)、[版本标签](https://api.github.com/repos/thaler-lab/EnergyFlow/tags)、[许可](https://raw.githubusercontent.com/thaler-lab/EnergyFlow/master/LICENSE) | 现指向 thaler-lab/EnergyFlow；v1.4.0 = `7c9e3309ac420a00eeb00702e4078434a400fca0`，主包 GPL-3.0-or-later，内含其他授权说明。[EFP 示例](https://raw.githubusercontent.com/thaler-lab/EnergyFlow/v1.4.0/examples/efp_example.py) 是分类；[名称带 regression 的示例](https://raw.githubusercontent.com/thaler-lab/EnergyFlow/v1.4.0/examples/efn_regression_example.py) 是 EFN 质量回归，均非该图。 |
| [数据文档](https://energyflow.network/docs/datasets/)、[v1.4.0 加载模块](https://api.github.com/repos/thaler-lab/EnergyFlow/contents/src/energyflow/datasets?ref=v1.4.0)、[数据目录](https://api.github.com/repos/thaler-lab/EnergyFlow/contents/src/energyflow/data?ref=v1.4.0) | MOD/CMS、Z+jets Delphes、qg_jets、qg_nsubs；后者为 100k 个夸克/胶子喷注的 45 个 N-subjettiness 数值，不是三类粒子级事件。未见相应回归输入。 |
| [Zenodo：arXiv](https://zenodo.org/api/records?q=%221712.07124%22&size=5) / [DOI](https://zenodo.org/api/records?q=%2210.1007%2FJHEP04%282018%29013%22&size=5)、[DataCite 数据集：arXiv](https://api.datacite.org/dois?query=%221712.07124%22&resource-type-id=dataset) / [DOI](https://api.datacite.org/dois?query=%2210.1007%2FJHEP04%282018%29013%22&resource-type-id=dataset) | 四个元数据查询均报 total=0。[Zenodo 标题短语](https://zenodo.org/api/records?q=title%3A%22Energy%20Flow%20Polynomials%22&size=5) 返回 6542205（幂计数关系笔记本）和 21676411（另一篇 shower 论文的数据）。[DataCite 短语](https://api.datacite.org/dois?query=%22Energy%20flow%20polynomials%22&resource-type-id=dataset) 返回两条同名的后一研究记录。 |

**未完成的外部核查。** [HEPData 搜索](https://www.hepdata.net/search/?q=1712.07124&format=json) 与 [INSPIRE 键直查](https://www.hepdata.net/record/ins1644358?format=json) 各 30 秒超时，不能记作零命中。[论文旧站](https://pkomiske.github.io/EnergyFlow) 的提取服务返回 422，非站点不存在的证明；已查现站和历史源码。部分网页提取到 50,000 字符为止；对仓库改查独立子目录。未穷举提交、私库或未索引存储，未联系作者。

## 3．可查到但须排除的数据

下列档案的 API 均标 CC BY 4.0。仅查元数据，未下载文件，MD5 是档案声明，不是本机复算。与原图相似的切选不能替代出处和过程核验。

| 档案 | 字段及排除理由 |
|---|---|
| [Pythia8 QG v1](https://zenodo.org/api/records/3164691)，[历史 v0](https://zenodo.org/records/2658764) | v1 的 X 为每粒子 pT、y、φ、PDG ID，零填充；标签为 q/g。即使去掉 b、c 的版本用了 8.226 和相同喷注 pT 窗，仍是 14 TeV、Z→νν 加 q 或 g、R=0.4，来源是 arXiv:1810.05165。含重味版为 8.235。示例 QG_jets.npz 的 MD5 为 `f5d052f10a79c6e8b9382637aca0ef52`。 |
| [Herwig7.1 QG v1](https://zenodo.org/api/records/2664330) | 概念记录解析到 DOI 10.5281/zenodo.3066475；类似四列及分类标签。Herwig 7.1.4、14 TeV、Z+jet、R=0.4。 |
| [Top Quark Tagging Reference v0](https://zenodo.org/api/records/2603256) | 同为 R=0.8，但 14 TeV、无 MPI、Delphes ATLAS 粒子流、pT 550–650 GeV、有真值匹配，最多保留前 200 个成分的四动量。 |
| [Boosted Top & QCD](https://zenodo.org/api/records/16986897) | 2025-08-28，API 无版本号。四列与标签；虽有 R=0.8 和 500–550 GeV，却用 PYTHIA 8.331 / Herwig 7.3.0、η 选择、top 匹配，多候选随机挑选；没有 WW 类。 |

## 4．v2 的明确规定与实现假设

### 事件、切选和卡片

- §5.2（第 28 页）规定 pp、13 TeV、PYTHIA 8.226 默认 tune/shower，开启强子化与 MPI，部分子级 pT 下限 400 GeV。QCD dijet、WW 全强子、tt̄ 全强子。只取末态非中微子，先按原四矢量取得 y，再保持 pT、y、φ 置零质量，然后 FastJet 3.3.0 anti-kT R=0.8。R=0.4 属于另一个 q/g 任务。§2.3 脚注中的一般投影讨论不能替代 §5.2 的明确顺序。参考文献 [118] [PYTHIA 8.2](https://arxiv.org/abs/1410.3012)、[119] [FastJet](https://arxiv.org/abs/1111.6097)、[120] [anti-kT](https://arxiv.org/abs/0802.1189)。
- 原句为 “The hardest jet with rapidity |y| < 1.7 and 500 GeV ≤ pT ≤ 550 GeV was kept.” 未给操作顺序。任务书取全局最硬后切选，使用重组 jet 的矢量 pT。后出的作者程序用 [SelectorNHardest && 两个运动学选择](https://github.com/pkomiske/EventGeneration/blob/99d600ff90f4358f99d67b60c332cd8b3f0b1ca5/src/EventGenerator.cc#L495-L499)，本地 [Selector.hh](<../env/build/fastjet-3.3.0/include/fastjet/Selector.hh#L381-L397>) 明示两边作用于原列表；若取一个，支持全局领先优先。不是 2018 年实现的直接证据。
- [作者 EventGeneration](https://api.github.com/repos/pkomiske/EventGeneration) 由 GitHub 标注 GPL-3.0，建于 2020-06-19；[源码快照](https://api.github.com/repos/pkomiske/EventGeneration/contents/src/EventGenerator.cc?ref=99d600ff90f4358f99d67b60c332cd8b3f0b1ca5) 行 452–470、525–529 给出过程开关与 pTHat 参数。该库有匹配和额外上下限逻辑，不可整体照搬。现场三张卡的过程开关符合此旁证，但不是作者原卡。

| 本地卡 | 开关与 8.226 过程码 | 核查依据 |
|---|---|---|
| [QCD](<../configs/qcd.cmnd>) | HardQCD:all，111–116 和 121–124，含重味；不加单独 2→3 | [过程目录](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/QCDProcesses.xml#L114-L219>)、[容器](<../env/build/releases-pythia8226/src/ProcessContainer.cc#L1309-L1357>) |
| [W](<../configs/w.cmnd>) | WeakDoubleBoson:ffbar2WW，233 | [电弱过程](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/ElectroweakProcesses.xml#L195-L198>) |
| [Top](<../configs/top.cmnd>) | Top:gg2ttbar 和 Top:qqbar2ttbar，601/602；保留默认 Wd、Ws、Wb 而非人为强制 100% Wb | [top 过程](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/TopProcesses.xml#L11-L20>)、[衰变表](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/ParticleData.xml#L178-L183>) |

- 两张信号卡均先 `24:onMode = off` 再 `24:onIfAny = 1 2 3 4 5`。[模式规则](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/ParticleDataScheme.xml#L350-L370>) 不分粒子与反粒子，结合 [W 表](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/ParticleData.xml#L298-L309>) 留六个双夸克道及其电荷共轭；不排除后续重味衰变产生的轻子。这里是静态核查，非事件记录验收。
- [PhaseSpace:pTHatMin](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/PhaseSpaceCuts.xml#L49-L58>) 取 400 GeV；[2→2 源码](<../env/build/releases-pythia8226/src/PhaseSpace.cc#L1559-L1569>) 给出 p̂T²=(t̂û−m₃²m₄²)/ŝ，[角域约束](<../env/build/releases-pythia8226/src/PhaseSpace.cc#L1235-L1241>) 作用于硬散射出射对，包括衰变前的 W 或 top。不是 mT、末态粒子阈值或最终喷注阈值。
- 三卡均设 `PhaseSpace:increaseMaximum = on`。该开关[默认关闭](<../env/build/releases-pythia8226/share/Pythia8/xmldoc/PhaseSpaceCuts.xml#L234-L259>)，不是论文明确值。开启后若超出截面上界则提高上界，之前的事件相对权重可能过高。应核对超限频率、单位权重和日志；断点从分片初始种子重跑，不仅恢复随机数状态。

### 质量、τ 与 EFP

1. **质量分母存在实质差别。** §2.2 式 (2.4) 明定用于 §§5–6 的强子权重为 zᵢ=pTᵢ/S，S=ΣpTᵢ，原符号为 pT,J；第 11 页式 (2.7) 明称 “jet (scalar) transverse momentum”。表 5 和图中质量写 mJ/pT,J，没有再定义分母。沿用论文符号应读为 mJ/S；但未取得回归真值源码，不能断言作者程序。任务书 §4 指定的是 mJ/P，P=|Σp⃗Tᵢ|。P≤S，因此 mJ/P 通常偏高，比例 S/P 逐喷注变化，不能整体缩放修正。建议主协议按任务书 §1 的优先级记录选择；如采用矢量版本，明列与式 (2.7) 的差异。两者均使用成分四矢量和的不变质量，均不改变矢量 pT 切选或 EFP 的 S。
2. **τ 的量纲和半径。** 表 5（第 29 页）指定 β=1、kT axes，未列 measure 或库版本。[54] [Thaler–Van Tilburg 1011.2268v3](https://arxiv.org/pdf/1011.2268) 与 [55] [1108.2701v2](https://arxiv.org/pdf/1108.2701) 的式 (2.1)–(2.2) 都以初始 jet 半径 R₀ 归一化；后者明确 Δy，d₀=S R₀^β。记 Aₙ=Σ pTᵢ minₐ ΔRᵢₐ，两篇直接引用对应 Aₙ/(0.8 S)。[57] [Datta–Larkoski 1704.08249v2](https://arxiv.org/pdf/1704.08249) 式 (2.1) 无 R₀，使用排他 kT、E-scheme；引用场景是 §6 的基函数，不是表 5 的直接定义。无作者源码时任务书备用 Aₙ/S 必须标假设。与备用定义相比，按 [54,55] 的 τ₂ 放大 1.25 倍，τ₂₁ 不变；同样本线性回归同向缩放后 r 不变，故不能靠 r 鉴别。τ₂₁ 为直接目标，零分母不能用常数填补。
3. **轴和测度。** 本地 fjcontrib 1.045、[Nsubjettiness 2.2.5](<../env/build/fjcontrib-1.045/Nsubjettiness/VERSION>)。[KT_Axes](<../env/build/fjcontrib-1.045/Nsubjettiness/AxesDefinition.hh#L395-L405>) 使用 [exclusive_jets_up_to](<../env/build/fjcontrib-1.045/Nsubjettiness/AxesDefinition.hh#L232-L239>)、E_scheme、Best、NO_REFINING，[max_allowable_R = 1000](<../env/build/fastjet-3.3.0/src/JetDefinition.cc#L40>)。此轴聚类半径不是 R₀。[默认 pt_R](<../env/build/fjcontrib-1.045/Nsubjettiness/MeasureDefinition.cc#L215-L240>) 用 perp() 和 squared_distance；[归一项](<../env/build/fjcontrib-1.045/Nsubjettiness/MeasureDefinition.hh#L250-L253>) 为 pTᵢ R₀^β。NormalizedMeasure(1,1) 等价于 UnnormalizedMeasure(1) 后除 S；NormalizedMeasure(1,0.8) 实现上述直接引用约定。不能混用或二次归一。
4. **图基与实现。** 式 (2.1)、(2.4) 规定每顶点独立求和，重边反复相乘，θ=ΔR^β。表 2a 的 d=0…7 全图逐阶为 1、1、3、8、23、66、212、686，故累计 13、314、1000（含一次常数），至 7 阶连通累计 490。表 4a 在 d=6、7 各有 1、3 个 χ=4 全图，不得省略。[EnergyFlow 接口](https://energyflow.network/docs/efp/)、[本机 measure.py](<../env/venv/Lib/site-packages/energyflow/measure.py#L107-L111>)、[归一化](<../env/venv/Lib/site-packages/energyflow/measure.py#L226-L234>)、[坐标调用](<../env/venv/Lib/site-packages/energyflow/measure.py#L406>) 支持 hadr、β=κ=1、normed=True、输入 pT,y,φ。角差在单周期输入中按圆周最短距离处理。本机 1.4.0 此文件与 [上游标签源码 API](https://api.github.com/repos/thaler-lab/EnergyFlow/contents/src/energyflow/measure.py?ref=v1.4.0) 解码字节的 SHA-256 均为 `c58fc3076cfde9cebea214ad099302530ee0264d343016bbd79be7ee52da0be8`；不代表整包或历史程序相同。

### 回归和图注

§§5.2–5.3：每类 200k，75%/25% 即 150k/50k。式 (5.3) 为样本平方误差和，sklearn LinearRegression 无正则。第 29–30 页把按**预测值**第 5–95 百分位成对保留限定于相关性评估；按任务书直方图用全部有效测试样本。图 3（印刷第 31 页）按行是质量、τ₂、τ₂₁，列是 QCD、W、top；累计 d≤3、6、7，EFP β=1。仅 (g) 是典型单叉的 Sudakov 安全区，图注预期 W、top 的 τ₂₁ 分布吻合优于 QCD。图 (g) 可读到 1.5 刻度，任务书约 1.37 的估计不能当边界。第 30 页的 d≤7 时 IRC 安全目标截尾 r>0.98 是论文参照，不是本次测量。

## 5．仍缺证据

要把“独立再生成”改称“使用作者原样本”，须有作者或档案明确绑定此图的粒子文件、版本、许可、校验和、事件标识、字段和切选说明。要确认逐喷注一致，还缺原卡、随机流和切分、轴定义与 measure、质量分母、回归及分箱代码。没有这些证据时只报告实际采用的配置、证据强度和可能影响；本核查不证明运行成功，也不替代正式事件与指标审计。
