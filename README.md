# EFP_Fig3 · Figure 3(a–i) 独立再生成 · r1

**入口：** [中文报告](reports/中文复现报告.md) · [独立复核](reports/独立复核.md) · [偏差清单](reports/偏差清单.md) · [合图](figures/Figure3.pdf) · [对照页](figures/comparison.pdf) · [最终逐组判定](results/panel_status_final.csv) · [全部指标](results/metrics.csv) · [字段、单位和索引](results/字段说明.md)。

目标和验收以[任务书](refs/EFP_Figure3_DSH.md)及追加存储协议为准。论文：[Komiske, Metodiev & Thaler, arXiv:1712.07124v2](https://arxiv.org/abs/1712.07124v2)，2018-04-03，§2、§§5.2–5.3、表 2/4/5、图 3。参考 PDF 是用户提供的本地副本，仅用于定义、箱边、坐标和引用对照。正式图封存后用原图真值灰色区域作近似尺度诊断；未将原图高度用作任何实验曲线或训练输入。本包供本地科研复核，未重新许可论文或第三方代码。

## 先分清运行目录

正式目录 F:/Research/01_Projects/EFP_Fig3，所有命令都在相应项目根用 **PowerShell 7** 顺序执行，不可并发启动两个调度器。目录内 runs/smoke、runs/bench、runs/stability 只用于验证与估算，分别为每类 100、1000、10000。正式结果直接在根目录，不在 runs 下。每类独立生成，三类各 200000 是协议规模；实际数和无定义比值看 [cutflow](results/cutflow.json) 和 [诊断](results/diagnostics.json)。

- [协议](protocol.md)由生成锁绑定；其实际命令、环境和恢复说明以本页为附件，不能在结果产生后回改。主假设：首领先行，选择用矢量 pT，回归质量用原文式 (2.4)/(2.7) 的标量分母 S，τ 用 KT_Axes 和 UnnormalizedMeasure(1)/S。不是作者原数据。生成卡、默认 tune 与拒绝抽样上界变动见 [物理说明](reports/physics.md)。
- [来源核查](reports/provenance.md)、[EFP 计算](reports/efp.md)、[回归](reports/analysis_method.md)、[绘图](reports/plotting.md)、[审计设计](reports/audit_design.md)是**开发时点**记录。里面的样例、待验项、用时不能充当正式结论。最终以正式证据和独立复核为准。旧版失败、保留证据和恢复方法见[异常记录](reports/失败与恢复.md)。
- 轻量包不是生产根目录。含参考副本、源码、约定、模型、图、统计、关键日志与哈希索引，不含粒子、完整特征、划分数组、逐事例预测数组、编译环境及所有分片日志。完整生成日志和唯一大数据留原机。由 state/data_index.json 的 shards[类/四位片号] 读取相对路径和 SHA-256，按 [数据字典](results/字段说明.md) 和 [拟合清单](results/analysis_manifest.json) 接回本地证据。state/lock.json 内有每个片的实际种子。勿用含旧清单的解压目录直接生成。开发期来源报告中的 env/build、env/venv 本机源码链接仅在完整根或相应的冷构建目录有效。轻量包不含第三方依赖源码树。

解压前验证：从完整根执行下列命令。独立接收者可改用解压副本内同名脚本和 Python ≥3.11 的标准库，指定实际 ZIP 路径。包内 DELIVERY.json 逐项列字节数和 SHA-256，包外另有 .sha256；文件摘要用于检错，不等同于第三方数字签名。

~~~powershell
. ./env/local.ps1
& $py env/release.py --verify delivery/EFP_Fig3_r1_light.zip
~~~

## 现有完整根：断点续跑 / 核验

先查看 state/latest.json 指向的 PID、logs/对应编号/exit.json 和 state/stage.json；state/progress.json 仅为最近一次并行阶段观测，不是整个任务的最终标志。仍有进程在工作时不要重启。确认已退出后，缺阶段或分片用下列入口。Windows 字节锁阻止同一根重复运行，已提交分片重验哈希，未提交片按同一种子从头生成。若已完整则核对已有签名、ID 与拟合清单，不改测试结果。禁止手工跳过签名或换种子补洞。

~~~powershell
Set-Location F:/Research/01_Projects/EFP_Fig3
. ./env/local.ps1
& $py -u src/pipeline.py --stage formal --workers 12
if ($LASTEXITCODE) { throw 'Inspect latest invocation and exception.log' }
~~~

仅核验已齐备的正式阶段用下列命令。第二条为综合验收入口，第一条已经包含在第二条内，任选其一。综合入口会启动短时重放（每类尾片一次），不用于增加样本；需保留本机审核脚本 F:/dsh/skills/academic-figures/scripts/{audit_pdf,verify_overlap_pixel}.py，摘要见 state/additional_audit.json。其余核心科学程序不依赖 DSH。单次核验日志单列在 logs/accept-*。

~~~powershell
. ./env/local.ps1
& $py -u src/pipeline.py --stage formal --verify --workers 4
# Or: recheck generator, tests, all shards, independent axes, extremes and plots.
& ./env/verify_run.ps1
~~~

缺开发门槛须先恢复相应开发阶段。不同输入、修改代码或缓存冲突时保留旧目录与日志，在隔离目录重新建立相关阶段并给新协议新编号。若内存不足，先降低并行度；正式拟合开始前必须有 8.5 GB 以上可用内存，单类处理，禁止降低阶数。分片调度内存软限 24 GB，检查系统余量 2.4 GB；实际峰值以各次 exit.json 的秒级采样为准。若预估项目总量达到 60 GB，暂停新大文件，保留状态；25 GB 为警戒线。勿将新运行、缓存或输入放在 C 盘，勿删除其他项目。开始新实验时需另核算母目录合计；调度器只统计其自身运行根。

## 只重画，不生成、不拟合

在完整根运行下列隔离验证。程序只拷贝绘图脚本、标签、箱边、坐标、参考 PDF 和测试计数到 env/tmp；用相同的正式命令重画，再核对像素及字节摘要。不会覆盖已封存的图。完整图集路径见 figures/。轻量解压根使用本机已构建的同一解释器执行第二种办法，**只在单独的解压副本中运行**，不能直接覆盖正式根。图 3 的独立 (g) 重画为 [SVG](results/independent_g.svg)，由独立验证器从原始预测数组另算，非主绘图脚本生成。

~~~powershell
. ./env/local.ps1
& $py tests/redraw_check.py --base .
~~~

~~~powershell
# From an extracted working copy under this project, with the original interpreter available:
. ./env/local.ps1
New-Item -ItemType Directory -Force env/tmp | Out-Null
& F:/Research/01_Projects/EFP_Fig3/env/venv/Scripts/python.exe src/plot.py --base .
~~~

## 正式补充核查（完整根）

运行综合验收后可执行以下命令。第一条从固定计数、指标和独立证据排版；第二至四条是测试暴露后的极值核查、真值峰位置与尺度对照；倒数第二条是独立复核员的只读复算。末条仅在原始完整根核对本次最终评定与盲审证据。均不改正式结果。已经存在的文件必须与重算值相同。详见[数值附表](reports/逐组数值附表.md)、[极值复算](results/extreme_replay.json)、[实验台账](reports/路由与实验台账.md)。本次验收日志为 logs/accept-20261216-021115-259。正式生产时的锁与正式验收时的收据是不同文件，不得互相代替。

~~~powershell
. ./env/local.ps1
& $py tests/summary_tables.py --base .
& $py -u tests/inspect_extremes.py
& $py tests/compare_peak_locations.py
& $py tests/reference_diagnostic.py
& $py tests/blind_review.py
& $py env/adjudicate.py
~~~

## 从空目录恢复

实测平台 Windows 10 x64 19045，PowerShell 7，CPython 3.12.14 x64，MinGW GCC 15.2.0（Octave 11.1.0 的 mingw64/bin 放在当前会话 PATH），ar、curl.exe。env/local.ps1 的 $base 指向现有系统解释器，**只是读取可执行文件**；新环境、下载与缓存都在项目。其他机器只在新目录副本中适配该路径。依赖锁见 env/requirements.lock；原始 C++ 源包地址、校验和与兼容改动见 env/build.py、env/compat/。需要访问固定的 Python 轮子和三个源码站，或预先将已验源包放在新运行的 env/vendor/。不要求 WSL、GPU 或全局 pip 安装。冷构建和重算验证记录见 logs/rehearsal1.log、logs/rehearsal_feature.json。DLL 含时间戳，勿用重编译文件替换已锁定环境。

以下从完整根或轻量副本复制**输入**，不复制数据及旧状态。目的地必须是这个项目下从未使用的目录。只有需要独立重新生成时才运行；不要为重画或核验重复占用大文件。示例默认使用四路起步；按本机分阶段实测并行度顺序执行，任何子命令失败即停止。安装步骤、各阶段、断点复用与重画分别实测，不声称另行完整重复生成了 60 万喷注。

~~~powershell
$ErrorActionPreference='Stop'
$dst='F:/Research/01_Projects/EFP_Fig3/rebuild-r1'
& ./env/new_run.ps1 -Destination $dst
Set-Location $dst
& ./env/setup.ps1
. ./env/local.ps1
& $py src/extract_bins.py
if ($LASTEXITCODE) {throw 'Reference or bin mismatch'}
foreach ($s in 'smoke','bench','stability','formal') {
    $workers=@{smoke=4;bench=8;stability=12;formal=12}[$s]
    & $py -u src/pipeline.py --stage $s --workers $workers
    if ($LASTEXITCODE) {throw "Stop at $s; inspect logs"}
}
& ./env/verify_run.ps1
~~~

初次运行可用 --until generation、--until features、--until plot 作分段断点。其后同一根重新执行对应阶段完整命令；不要混入其他根的分片。单个片的直接命令位于 state/generation/类/片号.json；临时输出路径需换为全新项目内路径，PYTHIA8DATA 指向 env/build/releases-pythia8226/share/Pythia8/xmldoc。tests/replay_seed.py 演示从冻结卡和种子完整重放，并用保存数组逆向打包比对字节。全量执行使用固定参数，无测试后调参。跨机器数值库与编译目标可能有末位差异，不能仅凭图片相似判断复现。
