# Figure 3 分箱与绘图记录（r1）

## 证据与结论

核对 refs/1712.07124v2.pdf 首页 arXiv:1712.07124v2 [hep-ph] 3 Apr 2018，PDF 第 32 页（索引 31，印刷页 31）图 3 及图注。原件 SHA256 ca522763c0da1105123ed136eb9229a3c3ebf26bcadb862c1bd000bb1c906ad3。refs/axes_page.png 仅供核对原版排布。refs/axes.json 保存刻度文字与位置、图框、路径索引、阶梯横坐标、误差和样式，不保存曲线高度。configs/bins.json 的 SHA256 为 fe538c9b60636f5fbe3e701196270995e1421c80bb2109d3cf5612540b9859e2。

每格都有 50 条不同的箱边，构成 49 个等宽箱。用图框左端作零点，对全部横轴刻度拟合每单位对应的 PDF 点数；用灰色路径首末横坐标确定等距网格，逐一检查四条路径的横坐标。最大刻度定位残差 0.0002491 pt 以内，最大网格残差 0.0003258 pt 以内。这是矢量输出精度下的恢复，不等同于取得作者未舍入的数组。全部横轴从 0 开始；右界等于末箱边。尤其 (g) 有 1.5 刻度，不能沿用截图估计 1.37。

格 | 首箱左边 | 末箱右边 | 箱宽
---|---:|---:|---:
a | 0.018249 | 0.527772 | 0.010398
b | 0.005600 | 0.519868 | 0.010495
c | 0.029617 | 0.531248 | 0.010237
d | 0.003259 | 0.430110 | 0.008711
e | 0 | 0.343221 | 0.007005
f | 0.001721 | 0.474059 | 0.009640
g | 0.028526 | 1.864288 | 0.037465
h | 0 | 1.374263 | 0.028046
i | 0.057110 | 1.439010 | 0.028202

## 实现与边界

表内仅显示六位小数；计算读完整数组。首边非零时，0 到首边之间没有箱，不能自动补箱。箱下溢指小于首边；画框左侧指小于 0，不能混用。最右边界计入末箱。逐条检查箱计数与上下溢之和等于全部有效测试数 N；密度为计数除以 N 和箱宽。未用百分位筛选或可见区域归一化。

src/plot.py 读取 BASE/results/histograms.json、configs/labels.json、configs/bins.json 和 refs/axes.json。按原刻度排版，保留无刻度纵轴；根据峰值和标注包围盒逐格留白。灰填充，黄绿、橙、红阶梯，仅 (g) 虚线；(c) 左上，其他右上，序号在图下。图例使用线段而非原版空框以突出虚实。开发阶段显示 DEV ONLY、每类规模和有效测试数；质量和 τ₂ 的测试数须与阶段匹配。仅 comparison.pdf 引入原文矢量，左侧标明出处。每个输出先写临时文件再替换。

## 运行与验证

在项目根目录执行（PowerShell）：

~~~powershell
. ./env/local.ps1
& $py src/extract_bins.py
& $py -m unittest discover -s tests -p 'test_plot*.py' -v
& $py src/plot.py --help
~~~

已执行上述命令。PyMuPDF VersionBind 2.2、NumPy 1.26.4、Matplotlib 3.11.2。重复提取哈希一致。4 项单元测试通过：矢量复算、计数与溢出、阶段识别、无数据标注布局。检查开发提示在 72、144、320 dpi 的宽度后缩短文字，复测处于图内。未用模拟样本作图。

截至本记录，尚无真实直方图可用于端到端绘制。待各阶段分析产物齐备后，由总控按实际阶段选用以下命令，并打开合图、各单图和对照页核查，不能把单测当作图像验收：

~~~powershell
. ./env/local.ps1
& $py src/plot.py --base runs/smoke
& $py src/plot.py --base runs/bench
& $py src/plot.py --base runs/stability
& $py src/plot.py --base .
~~~

预期输出 BASE/figures/ 下 Figure3a.pdf 至 Figure3i.pdf、Figure3.pdf、Figure3.png（320 dpi，4320 × 5280）及 comparison.pdf。仅重画时也需本地原文及 refs/axes.json；打包时保留引用或恢复路径。
