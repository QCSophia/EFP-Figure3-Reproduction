# Figure 3：回归与统计口径（r1）

本文给出分析方法和单测记录，不是物理结果。生成、分片验收、正式运行及独立复核由总控执行；本模块的完成标志不代表论文结论成立。

## 依据、真值和划分

核对 [论文 v2](https://arxiv.org/abs/1712.07124v2)（首页 2018-04-03），重点为 §2 式 (2.4)、(2.7)，§5.2、§5.3，式 (5.3)，表 5 及印刷页 31 的 Figure 3 图注。依据 [协议 R1-M](../protocol.md) 和 [接口](../configs/interface.md) 的事前修正，质量目标为四矢量不变质量除以组分横动量**标量和** S，即 \(m_J/S\)。切选时的矢量横动量 \(p_{T,\mathrm{vec}}\) 不作分母。此处采用文章明确的标量记号，不声称已拿到作者作图代码。

第二目标为上游保存的 \(\tau_2^{(1)}\)。第三目标直接以真值 \(\tau_2^{(1)}/\tau_1^{(1)}\) 训练，独立得到截距和系数，绝不以两项预测相除。仅比值目标排除 τ1 为零或非有限的记录，训练、测试分别计数，三个阶数共用各自掩码；测试文件保留原始 ID 顺序，无效比值的真值、预测、残差均为 NaN。所有有限正分母均保留；负 τ、比值上溢视为输入或数值故障，不能作小分母切选。质量和 τ2 不套用比值掩码。

按 qcd、w、top 顺序逐类处理。核对分片文件名顺序与 split.npz 的 id 完全相同；train、test 须为 int64 索引，75%/25%，无重复、交集或遗漏。只接受单位权重。加载单类完整 float64 特征，再按 [图索引](../configs/graphs.json) 的边数取列，核查各阶图数和唯一常数列。含常数累计列数为 13、314、1000；拟合去掉 d=0 列，截距只用一次。按阶、按掩码生成一次性训练和测试切片，类别间不复用系数。不持久化训练或测试特征副本。

## 事前固定的求解与数值审核

- 主解：scikit-learn 1.7.2 的 LinearRegression(fit_intercept=True, copy_X=False, n_jobs=1)。无正则、无标准化、无预测裁剪。训练掩码相同可多目标求解。稠密分支用 SciPy 1.15.3 的 DGELSD。已核对所装 sklearn/linear_model/_base.py:698–702、scipy/linalg/_basic.py:1434,1504。稀疏 LSQR 的 tol=1e-6 不适用于本分支。
- 设中心化设计矩阵为 n×p，p 不含截距。相对秩阈值 rcond=max(n,p)×2⁻⁵²，绝对阈值为 rcond×最大奇异值。记录原始最小、最大和最小保留奇异值，有效秩不含截距。若有效秩小于 p 或最小奇异值不超过最大值的 10⁻⁸，标记病态（含欠定）。阈值是实施约定，不是原文给定值。
- 独立复算全部拟合：单独中心化 [X,Y]，先以 Householder QR 得到上三角块 [Rₓ,Rᵧ]，只保留前 min(n,p) 行，既不构造完整 Q 也不求正规方程逆。对 Rₓ 用 DGESVD，保留大于同一相对阈值乘参考最大奇异值的奇异方向，计算最小范数解并还原截距。两种算法都使用训练数据，不用测试真值选择解。独立性限于算法及实现路径，底层同属 SciPy/LAPACK。
- 逐测试预测对照：要求数值秩一致且每项满足 |主解−参考| ≤ atol + rtol×|参考|。良态取 (1e-10, 1e-8)；病态预先取 (1e-6, 1e-5)，用于识别近共线及大系数抵消下的实质预测差异，绝不改变求解阈值。记录最大绝对差和均方根差。任一不满足标为 review，保留 sklearn 结果，不选取更贴合真值的一方。论文未给出作者的秩阈值。
- 硬故障包括输入损坏或不对齐、非单位权重、非有限解、某目标无有效训练或测试对、求解失败、箱计数不守恒等。可隔离的缺组标 incomplete，保留其他组；不为缺组造指标或直方图。上游配置损坏、版本不适用、校验冲突等全局错误直接停止。常量真值使 R² 无定义；不足两对或任一向量为常量时 Pearson 无定义，CSV 留空并标 review。

## 产物和字段

下列路径相对 BASE。样本名 sample 为 qcd、w、top；observable 顺序为 mass_pt、tau2、tau21；d 依次为 3、6、7。计数为整数，其余统计量无量纲，比例取 0 到 1，不是百分数。

- models/{sample}/d{d}.npz：columns 为原图清单中从零起算的非恒定特征索引；coef 形状 (3,p)，intercept 形状 (3,)。按 X[:,columns] @ coef.T + intercept 重算，最后应用比值有效掩码。
- results/predictions/{sample}.npz：测试顺序的 id、truth[N,3]、pred[N,3,3]、residual[N,3,3]；末两轴为目标和阶数。残差为预测减真值，不是绝对值。
- results/metrics.csv：每个成功拟合一行，键 panel,sample,observable,d；n_train、n 为该任务有效训练、测试数。mae、rmse、r2、r_full 均用全部有效配对；R²=1−残差平方和/真值离均平方和。仅 r_trim 按本组**预测**的 q05 和 q95（NumPy linear 插值）含边界筛选同一批真值与预测，n_trim 是实际保留数，分位点有并列时不强求 90%。
- ks 为两经验累积分布在合并样本支撑上的最大绝对差（非 p 值）；w1 为两组等权样本分别排序后对应位置差的绝对值均值。两者不截尾、不分箱。negative_rate 为预测小于零的比例。outside_rate、truth_outside_rate 统计画框 [0,最后箱边] 之外；hist_outside_rate、truth_hist_outside_rate 统计 [首箱边,最后箱边] 之外。truth_sd、pred_sd 取总体标准差，truth_iqr、pred_iqr 为四分位距。宽度用于比较 (g) 与 (h)(i)，不替代逐喷注相关性。
- results/histograms.json：各 panel 共用 [原图提取箱边](../configs/bins.json)，每格 edges 有 50 个值，形成 49 箱。n 是全部有效测试数。counts、under、over 按 truth、d3、d6、d7 分开；箱左闭右开，末箱含右端点。各系列箱计数总和加上下溢须等于 n。图中密度=计数/(n×箱宽)，不按可见范围重归一化。若首边大于零，落在零和首边之间的预测属于下溢而非画框外。
- results/diagnostics.json：samples 下按类别，tau1 分 train、test 记录 n、zero、nonfinite、valid、min_positive；fits 下按“目标/d阶数”记录求解审核量及 crosscheck。results/panel_status.csv 按 9 格×3 阶列出 stage、键、计数、status、execution、protocol、result、classification、crosscheck、reason 和相对证据路径。完整计算且无需数值复核为 complete；保留结果但需调查为 review；未算出为 incomplete。开发样本只作 method_validation。正式数值产物暂按 approximate_reproduction、pending_audit 处理，最终协议分类交独立审核，不由本脚本自动升级。仅正式 (a–f) 的 d≤7 用 r_trim 严格大于 0.98 作参照，未达到须调查，不能因此修改模型。其余形状和物理结论留待独立复核。
- results/analysis_manifest.json 最后提交，记录版本、代码/配置/各分片/划分及产物 SHA-256。输出先写同目录临时文件再原子提交。所有组执行成功返回 0，含需复核组时仍须看 review 数及状态表；缺组返回非零。相同入口重跑先验收摘要，已完成且校验通过则不重拟合。输入、代码、环境或已发布证据冲突时保留现场，不覆盖旧测试结果。修改协议须另设运行编号及隔离根目录。

## 复核命令与证据边界

从项目根目录运行。下列单测已执行，仅使用内存小型人工数组，13 项通过，警告按错误处理。覆盖乱序图索引、泄漏、病态与欠定、数值解不一致、直接比值、零分母、全无有效比值、分片 ID、截尾边界、溢出守恒及存档重算。

~~~powershell
. ./env/local.ps1
& $py -B -m pytest -q -p no:cacheprovider -W error tests/test_analysis.py
~~~

以下是总控在上游分片与划分通过核验后的分析入口，本文未执行。开发阶段 BASE 可替换为 runs/bench 或 runs/stability；正式阶段为项目根目录。请勿与调度器重复启动。

~~~powershell
. ./env/local.ps1
& $py src/analyze.py --base runs/smoke
& $py src/analyze.py --base .
~~~

单类正式特征裸数组为 200000×1000×8=1.60 GB；最高阶训练、测试切片约 1.20、0.40 GB。独立 QR 工作数组与主求解器临时数组按先后顺序使用。以上为数组容量估算，不是进程实测峰值；正式峰值、耗时、27 组结果、六项相关性和 (g) 的物理结论均以总控运行与核验记录为准。
