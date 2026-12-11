# 普通 Conv2d 轻量化：两种方案通俗图解

## 需求对齐
- 主题：普通 Conv2d 如何通过方案一 DW+PW、方案二 GAP+Linear 降低参数与计算量。
- 受众：希望理解结构与计算过程的模型研发人员；用途：内部技术讲解。
- 重点：通俗、图示、逐步计算、实际 features 层例子；明确方案二不属于深度可分离卷积。
- 页数：10 页，16:9，中文；不覆盖此前 PPT。
- 数值口径：batch=1、输入 32×32 灰度 patch；MACs 仅统计 Conv/Linear；理论收益不等于实测速度或精度。

## 全局视觉
- 1280×720；内容页 padding 60；白底、蓝色教学图解，深底仅封面和结束页。
- 正文 #12377F，主色 #175EEC，辅色 #8FBDF5，浅色 #E0ECFA，分隔 #C9DCF5，辅助 #50658A，深底 #0D2857。
- 中文思源黑体；标题 34px Bold；正文 18–20px；大数字 72–88px Barlow Condensed；圆角 8。
- 视觉母题：内容页标题下 1px 贯通细线；方案一用主蓝，方案二用浅蓝并附文字标签。
- 所有教学图均为内联矢量图，不使用外部图片；不生成或读取 PPT 页面截图。

## 逐页设计
1. title=普通 Conv2d 如何变轻？；type=cover；role=hero；rhythm=peak；layout=深底大字+两种方案抽象图；visual=普通卷积分叉到 DW+PW 和 GAP+Linear；density=约55字/图1/留白42%；anti_pattern=禁止数据表与页脚；description=点明两种方案、输出不变和通俗图解定位。
2. title=普通卷积：每个输出通道都要“看遍”所有输入通道；type=content；role=supporting；rhythm=valley；layout=左图右文；visual=多通道输入、3×3邻域、输出通道关系；density=约170字/图1/留白22%；anti_pattern=禁止直接使用公式开场；description=用“先观察局部，再汇总所有通道”的比喻解释普通Conv2d的空间与通道双重工作。
3. title=为什么计算量大：通道数和卷积核面积一起相乘；type=content；role=supporting；rhythm=valley；layout=左公式拆解右两个实例；visual=权重立方体+features.3和原描述头数字；density=约190字/图1/留白20%；anti_pattern=禁止只列公式无判断；description=用9×64×64=36864和8×8×128×256=2097152说明参数/计算量来源。
4. title=方案一：把“一件复杂工作”拆成两步；type=content；role=hero；rhythm=peak；layout=全宽分工流程图；visual=普通卷积→Depthwise→Pointwise；density=约160字/图1/留白24%；anti_pattern=禁止堆叠长段定义；description=用“各通道分别整理，再统一汇总”解释DW只处理空间、PW只处理通道，输出尺寸保持一致。
5. title=第一步 Depthwise：每个通道各用各的卷积核；type=content；role=supporting；rhythm=valley；layout=左多通道示意右features.3计算；visual=64个通道独立3×3卷积；density=约190字/图1/留白20%；anti_pattern=禁止画跨通道连线；description=groups=Cin，64通道对应64个独立3×3核，参数9×64=576，空间尺寸由stride决定。
6. title=第二步 Pointwise：在每个空间位置上汇总通道；type=content；role=supporting；rhythm=valley；layout=左1×1通道混合图右合并账单；visual=64个通道值经1×1权重得到输出；density=约190字/图1/留白20%；anti_pattern=禁止把PW画成空间卷积；description=64→64的PW有4096参数；与DW合计4672参数、1.196M MACs，相比features.3普通卷积降低87.33%。
7. title=同一个思路也能替换 8×8 全局描述头；type=content；role=hero；rhythm=peak；layout=原头与分解头上下对照+大数字；visual=128×8×8→DW128→PW256；density=约180字/图1/留白20%；anti_pattern=禁止在两卷积间添加BN或ReLU；description=8×8 DW学习每通道空间位置权重，1×1 PW完成128→256，参数/MACs从2097152降至40960，降幅98.05%。
8. title=方案二：每个通道只保留一个“平均分”；type=content；role=hero；rhythm=peak；layout=左GAP网格实例右Linear流程；visual=8×8网格求均值、Flatten、Linear128→256；density=约180字/图1/留白22%；anti_pattern=禁止将GAP误称为Depthwise；description=GAP对64个位置固定取均值，无参数、无位置权重；Linear有32768参数/MACs，头部降低98.44%，最终BN改用BatchNorm1d。
9. title=两种方案的核心差别：空间位置权重能不能学习；type=content；role=supporting；rhythm=valley；layout=非对称对照+选择建议；visual=可学习权重网格与固定1/64网格；density=约210字/图2/留白20%；anti_pattern=禁止50:50等分栏；description=对比空间信息、参数、计算量、适用场景，方案一保留更多表达能力，方案二更简但可能损失位置判别信息。
10. title=落地时按四步检查，并用分阶段实验验证精度；type=ending；role=hero；rhythm=peak；layout=深底四步检查+实验路径；visual=确定参数→替换→核对形状→训练评估；density=约210字/图1/留白30%；anti_pattern=禁止只写谢谢或宣称精度不变；description=检查Cin/Cout/kernel/stride、groups、输出256维、BN位置和旧权重不兼容；建议头部→features.3/5→features.1～5，跟踪精度、延迟和峰值内存。
