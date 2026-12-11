# m0 模型轻量化优化设计

## 需求对齐
- 主题：m0 的描述头与主干轻量化，方案一 Depthwise+Pointwise，方案二 GAP+Linear。
- 受众：模型研发与实验评估人员；用途：技术方案汇报与实验决策。
- 目标：讲清网络结构、设计目的、Conv2d 分解机制、三阶段差异和理论参数/MACs收益。
- 页数：13 页，16:9，中文；图示优先，公式和表格用于核对数值。
- 口径：输入 1×32×32、输出 256 维；MACs 仅统计 Conv/Linear；预期效果不等同于精度或实测延迟。

## 全局视觉
- 画布 1280×720，内容页 padding 60；页眉 60–84，标题 92–144，正文 160–612，页脚 620–640。
- 科技互联网风格：底色 #FFFFFF，正文 #12377F，主色 #175EEC，辅色 #8FBDF5，强调 #0036D8，浅色 #E0ECFA，分隔 #C9DCF5，辅助字 #50658A，深底 #0D2857。
- 中文思源黑体；标题 Bold，大数字 Barlow Condensed；圆角 8；内容页标题下 1px 贯通细线。
- 方案一用主蓝实色，方案二用浅蓝与文字标签区分；不只依赖颜色表达差异。
- 无外部图片素材；所有网络图、卷积图、GAP 图均为内联矢量图，图表为可编辑原生图表。

## 逐页设计
1. title=m0 模型轻量化优化设计；type=cover；role=hero；rhythm=peak；layout=深底大字+网络流矢量锚点；visual=锚点：主干到描述头的抽象网络；density=约55字/图1/留白45%；anti_pattern=禁止页脚与数据卡堆叠；description=交代两套方案、三阶段对照和256维输出目标。
2. title=原始 m0：描述头集中了 88% 的参数；type=content；role=supporting；rhythm=valley；layout=左图右文；visual=六层主干流程图+头部参数占比；density=约180字/图1/留白20%；anti_pattern=禁止把参数降幅等同于算量降幅；description=展示 features.0～5、原8×8头、2.384M参数和40.14M MACs，指出头部占参数87.96%但仅占MACs5.22%。
3. title=三阶段逐步扩大压缩范围，便于定位精度变化；type=content；role=supporting；rhythm=valley；layout=递增流程链；visual=阶段1→2→3替换范围图；density=约230字/图1/留白20%；anti_pattern=禁止三等分卡片；description=解释头部、features.3/5、features.1～5的渐进实验逻辑及控制变量意义。
4. title=普通 Conv2d 同时学习空间卷积与通道混合；type=content；role=supporting；rhythm=valley；layout=左机制图右实例；visual=输入网格、3×3核、输出通道关系图；density=约180字/图1/留白22%；anti_pattern=禁止只写公式无实例；description=用 features.3 的64→64卷积说明权重[64,64,3,3]、36,864参数和9.437M MACs。
5. title=方案一：8×8 全卷积拆成 Depthwise＋Pointwise；type=content；role=hero；rhythm=peak；layout=全宽流程+大数字；visual=128×8×8到128×1×1再到256×1×1的结构图；density=约180字/图1/留白20%；anti_pattern=禁止在两卷积间添加BN或激活；description=逐通道空间投影与1×1通道投影，8192+32768=40960，头部参数/MACs降低98.05%。
6. title=方案一用于主干：DW 提取空间，PW 完成通道投影；type=content；role=supporting；rhythm=valley；layout=双实例纵向流程；visual=features.3同分辨率和features.2下采样分解图；density=约240字/图2/留白16%；anti_pattern=禁止把stride=2放到PW；description=说明3×3 DW+1×1 PW保持输出形状，features.3与features.2单层MACs均下降87.33%。
7. title=方案二：GAP 固定空间聚合，Linear 只做通道投影；type=content；role=hero；rhythm=peak；layout=左GAP实例右参数锚点；visual=8×8网格求均值到Flatten/Linear/BN1d；density=约190字/图1/留白20%；anti_pattern=禁止把方案二误称为深度可分离卷积；description=GAP无参数，Linear 128→256为32768参数/MACs，头部降低98.44%，说明不学习空间位置权重。
8. title=两种头部的关键差别：是否学习空间位置权重；type=content；role=supporting；rhythm=valley；layout=非对称对比；visual=可学习位置权重与固定1/64权重对照图；density=约220字/图2/留白20%；anti_pattern=禁止50:50等分双栏；description=比较空间聚合、参数量、表达能力与实验定位，建议方案一优先、方案二作轻量基线。
9. title=方案一三阶段：参数从 2.384M 降至 0.077M；type=content；role=supporting；rhythm=valley；layout=左结构序列右精确表；visual=三条C/DS/H1网络序列+参数/MACs表；density=约260字/图1表1/留白12%；anti_pattern=禁止省略各阶段具体替换层；description=列出方案一三阶段完整替换范围，参数327840/165728/76768，MACs38.0846M/21.5286M/5.1569M及降幅。
10. title=方案二三阶段：最少 68,576 参数、5.149M MACs；type=content；role=supporting；rhythm=valley；layout=上结构带下指标表；visual=三条C/DS/H2网络序列+参数/MACs表；density=约260字/图1表1/留白12%；anti_pattern=禁止与上页采用相同左右布局；description=列出GAP方案三阶段结构，参数319648/157536/68576，MACs38.0764M/21.5204M/5.1487M及降幅。
11. title=第三阶段参数降幅达到 97.12%；type=content；role=hero；rhythm=peak；layout=巨型数字+横向条形图；visual=97.12%锚点和七模型参数对比；density=约130字/图1/留白24%；anti_pattern=禁止等宽KPI卡；description=比较原始m0、方案一/二三阶段总参数，强调第三阶段高压缩但需精度验证。
12. title=头部优化几乎不减整网算量，主干分解才带来 87% 降幅；type=content；role=supporting；rhythm=valley；layout=左横向条形图右读数；visual=七模型MACs对比和5.14/46.39/87.17读数；density=约160字/图1/留白20%；anti_pattern=禁止宣称延迟同比例下降；description=展示GAP三阶段MACs递减，解释头部仅5.14%、阶段二46.39%、阶段三87.17%，提示Depthwise硬件效率。
13. title=建议按“头部→深层→全主干”推进对照实验；type=ending；role=hero；rhythm=peak；layout=深底行动路径+指标清单；visual=三步实验路径和评估指标；density=约210字/图1/留白32%；anti_pattern=禁止只写谢谢、禁止把理论收益写成实测精度；description=建议同阶段比较两种头，再扩大主干范围；跟踪FPR@TPR95、距离间隔、验证损失、真实延迟和峰值内存；注明尚未训练新权重。
