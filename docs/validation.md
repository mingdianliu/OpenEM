# 验证：对 Tidy3D 官方案例的逐本对照

OpenEM 的正确性判据不是「看起来合理」，而是**把 Tidy3D 官方 example library 的 notebook 整本跑一遍，
逐个数字、逐张图与参考实现对照**。这一页是结果，判定口径见下一节。

> **网格来自 Tidy3D，材料由 OpenEM 自己算。** OpenEM 读的是 `td.Simulation` 对象，网格线直接用 Tidy3D 客户端
> 算好的那一份，这样两侧的网格完全一样。每个网格点上用什么材料、界面穿过一格时两种材料怎么平均，以及时间步进、
> 边界、光源和监视器读出，都是 OpenEM 自己算的。所以表里的差别既有求解器的，也有材料平均的。
> 2026 年 9 月那一轮用的还是客户端算好的材料，个别行写明了逐项数据来自 9 月，那些数据就是这样来的。
> 用 `openem.em` 写的仿真不在这一页里，它们的网格也由 OpenEM 自己划分。

本页列出 **128 本**判定为一致 / 基本一致 / 轨迹差异的 notebook
（一致 81、基本一致 23、轨迹差异 24）。
另有 12 本未列入，原因见文末。

**每本的逐项对照数据都在 [`comparisons/`](comparisons/) 里**：合计 6,641 个配对数字与 1,171 张图，
每个数字都给出参考值、OpenEM 的值和相对差，每张图给出像素差。表里每一行的「逐项数据」链到对应那页；
字段定义与比对方法见 [`comparisons/README.md`](comparisons/README.md)。

## 判定口径

| 判定 | 含义 |
|---|---|
| **一致** | 可比数字与结论量的最大相对差 ≤5%，图无真差异 |
| **基本一致** | 5%～20%，或差异集中在近零量、指标本身不收敛的量上 |
| **轨迹差异** | 正向结果（有梯度的还有首步梯度）对得上，但非凸优化或随机搜索跑满后两侧走到不同设计——这类**本质不可比**，官方自己重跑轨迹也不同 |

「可比数字」指 notebook 打印出来、两侧能一一对齐的数；「结论量」是那本 notebook 真正要得出的物理结论
（透射率、品质因子、耦合效率之类），最后一列给的就是它。

判定为**有差异 / 能力缺口 / 参考存疑 / 不能跑**的不在本页，理由见文末。

## Tutorial（入门教程）（33 本）

| 例子 | 计算量（格×步） | 判定 | 结论量（参考 / OpenEM，相对差） | 备注 |
|---|---:|---|---|---|
| [Primer](https://www.flexcompute.com/tidy3d/examples/notebooks/Primer/) · [逐项数据](comparisons/Primer.md) | 4.618e+07 | 一致 | 教学用例，90 个打印数字全部相同；场分布一致 | 用现在的代码整本重跑（26/26）：90 个可比数字全部相同，6 张图像素差 ≤6.3%；像素差来自图里的文字排版 |
| [Gyrotropic](https://www.flexcompute.com/tidy3d/examples/notebooks/Gyrotropic/) · [逐项数据](comparisons/Gyrotropic.md) | 9.356e+07 | 一致 | 旋磁介质里偏振面的旋转（图） | 用现在的代码整本重跑（19/19）：3 张图像素差 ≤8.5% |
| [SourceNormalization](https://www.flexcompute.com/tidy3d/examples/notebooks/SourceNormalization/) · [逐项数据](comparisons/SourceNormalization.md) | 2.219e+08 | 一致 | 偶极子的辐射功率：1.34e-3 / 1.33e-3 W（0.7%），解析值 1.33e-3<br>平面波的电场：1.009 / 1.006 V/µm（0.3%） | 用现在的代码整本重跑（37/37）：3 个可比数字最大差 0.7%，12 张图像素差 ≤8.2%；第 33、36 号单元的均匀电流片，辐射功率是 139.2 / 135.0 W，解析值 134.9 W |
| [CustomFieldSource](https://www.flexcompute.com/tidy3d/examples/notebooks/CustomFieldSource/) · [逐项数据](comparisons/CustomFieldSource.md) | 2.486e+09 | 基本一致 | 只给电场时的前向功率：2.18e-3 / 1.98e-3（9%），精确值 2.085e-3<br>同时给电场和磁场：8.53e-3 / 8.33e-3（2%），精确值 8.339e-3 | 用现在的代码整本重跑（16/16）：5 张图像素差 ≤11.7%；场分布一致；精确值按给定的场分布算出 |
| [TimeModulationTutorial](https://www.flexcompute.com/tidy3d/examples/notebooks/TimeModulationTutorial/) · [逐项数据](comparisons/TimeModulationTutorial.md) | 5.761e+09 | 基本一致 | 调制引起的光子数相对变化，按衍射级相加：−0.00898 / −0.00753（16%），按通量算：−0.00875 / −0.00860（1.7%） | 用现在的代码整本重跑（27/27）：2 个可比数字里 1 个差 5% 以上，3 张图像素差 ≤8.3%；精确值是 −0.0026 和 −0.0019，两侧在这套网格上都没有算准；网格加密到 1.5 倍以上，OpenEM 到 −0.0026～−0.0016 |
| [BeerLambert](https://www.flexcompute.com/tidy3d/examples/notebooks/BeerLambert/) · [逐项数据](comparisons/BeerLambert.md) | 8.863e+09 | 一致 | 吸收的总功率：0.99 / 1.00（1.0%），精确值 0.99 | 用现在的代码整本重跑（9/9）：4 个可比数字最大差 1.0%，3 张图像素差 ≤1.9% |
| [ModeSimulation](https://www.flexcompute.com/tidy3d/examples/notebooks/ModeSimulation/) · [逐项数据](comparisons/ModeSimulation.md) | 1.483e+10 | 一致 | 第 8 号单元三个模式的有效折射率：1.754749、1.702838、1.452819 / 1.754749、1.702838、1.452807，TE 占比：0.013729 / 0.013728（介电常数由 OpenEM 算） | 用现在的代码整本重跑（37/37）：298 个可比数字里 19 个差 5% 以上，20 张图像素差 ≤9.4%；差 5% 以上的数都在第 7～14、32～37 号单元：那里直接调用 Tidy3D 客户端自带的模式求解器，不经过 OpenEM，而且没有对界面上的介电常数做平均，有效折射率因此差到 4.3% |
| [ModeSolver](https://www.flexcompute.com/tidy3d/examples/notebooks/ModeSolver/) · [逐项数据](comparisons/ModeSolver.md) | 1.483e+10 | 一致 | 各模式的有效折射率曲线（图），相差约 0.0001 | 用现在的代码整本重跑（34/34）：12 个可比数字全部相同，19 张图像素差 ≤6.3%；其中的模式由 Tidy3D 客户端自带的模式求解器解，介电常数由 OpenEM 算 |
| [TFSF](https://www.flexcompute.com/tidy3d/examples/notebooks/TFSF/) · [逐项数据](comparisons/TFSF.md) | 1.541e+10 | 基本一致 | 前三例，光源框外面的漏光：参考值 1e-11～1e-8，OpenEM 2e-14～1e-11，都等于零；注入的功率 1.01625 / 1.01625<br>第四例，散射场的分布一致，幅度差 10% | 用现在的代码整本重跑（25/25）：6 个可比数字里 4 个差 5% 以上，11 张图像素差 ≤14.0%；第四例里，散射场可以用两种办法得到：直接用这种光源，或者用平面波算两次再相减。参考的两个结果彼此差 10%，OpenEM 的两个结果差 0.02% |
| [VizData](https://www.flexcompute.com/tidy3d/examples/notebooks/VizData/) · [逐项数据](comparisons/VizData.md) | 2.373e+10 | 一致 | 中心频率的通量：0.977 / 0.978 W（0.1%） | 用现在的代码整本重跑（36/36）：16 个可比数字最大差 0.2%，8 张图像素差 ≤8.4%；像素差来自图里的文字排版 |
| [GratingEfficiency](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingEfficiency/) · [逐项数据](comparisons/GratingEfficiency.md) | 2.767e+10 | 一致 | 各衍射级的功率之和，正入射：0.9984 / 1.0002（0.2%），斜入射：1.0007 / 1.0000（0.1%） | 用现在的代码整本重跑（17/17）：19 个可比数字最大差 0.2%，7 张图像素差 ≤8.3%；各级的衍射角相同 |
| [StartHere](https://www.flexcompute.com/tidy3d/examples/notebooks/StartHere/) · [逐项数据](comparisons/StartHere.md) | 2.904e+10 | 一致 | 偶极子的 Ey 场分布（图） | 用现在的代码整本重跑（12/12）：4 个可比数字全部相同，1 张图像素差 ≤2.7%；打印的数字是网格的大小，全部相同 |
| [TidyFab0GC](https://www.flexcompute.com/tidy3d/examples/notebooks/TidyFab0GC/) · [逐项数据](comparisons/TidyFab0GC.md) | 3.570e+10 | 轨迹差异 | 存档里那个仿真，频带内的平均值：0.0457 / 0.0455（0.5%），最大值：0.0875 / 0.0873（0.2%） | 没有用现在的代码整本重跑：它依赖的 photonforge 需要密钥；这里的数来自用现在的代码单独重算存档里的仿真，逐项数据是 2026 年 9 月整本跑的那次 |
| [BoundaryConditions](https://www.flexcompute.com/tidy3d/examples/notebooks/BoundaryConditions/) · [逐项数据](comparisons/BoundaryConditions.md) | 4.539e+10 | 一致 | 各类边界条件下的场分布（14 图） | 用现在的代码整本重跑（17/17）：14 张图像素差 ≤28.1%；只有第 13 号单元的图差得多（15%～29%）：那里的偶极子工作在波导截止频率附近，吸收边界本来就吸收不好，图样取决于各自的吸收边界；其余的图像素差 ≤0.7% |
| [ModalSourcesMonitors](https://www.flexcompute.com/tidy3d/examples/notebooks/ModalSourcesMonitors/) · [逐项数据](comparisons/ModalSourcesMonitors.md) | 4.779e+10 | 一致 | 中心频率的通量：1.0000 / 1.0000，基模的前向功率：1.0000 / 1.0000 | 用现在的代码整本重跑（26/26）：23 个可比数字里 1 个差 5% 以上，11 张图像素差 ≤4.4%；唯一差 5% 以上的数是反方向的功率，1e-9 量级，等于零；光源频带以外（1.94 µm），宽带光源的归一化功率是 1.015 / 0.967 |
| [Symmetry](https://www.flexcompute.com/tidy3d/examples/notebooks/Symmetry/) · [逐项数据](comparisons/Symmetry.md) | 5.285e+10 | 一致 | 用和不用对称性时的场分布（23 图） | 用现在的代码整本重跑（29/29）：23 张图像素差 ≤15.2%；像素差最大的那张图是一个模式，两侧差一个正负号，而模式的正负号可以任意取 |
| [AnimationTutorial](https://www.flexcompute.com/tidy3d/examples/notebooks/AnimationTutorial/) · [逐项数据](comparisons/AnimationTutorial.md) | 6.009e+10 | 一致 | 时域场动画的各帧（3 图） | 用现在的代码整本重跑（13/13）：3 张图像素差 ≤5.3% |
| [BroadbandPlaneWaveWithConstantObliqueIncidentAngle](https://www.flexcompute.com/tidy3d/examples/notebooks/BroadbandPlaneWaveWithConstantObliqueIncidentAngle/) · [逐项数据](comparisons/BroadbandPlaneWaveWithConstantObliqueIncidentAngle.md) | 6.675e+10 | 一致 | 两种入射方式的透射谱（图）：和存档的结果最多差 0.001，和传输矩阵的精确值最多差 0.0016 | 用现在的代码整本重跑（18/18）：1 个可比数字里 1 个差 5% 以上，3 张图像素差 ≤10.1%；差 5% 以上的那个数是两次仿真的价格之比，不是物理量；像素差最大的是场图，参考的光源在最低的频率上往回多漏了一点功率（0.120，精确值 0.1085，OpenEM 0.108） |
| [FieldProjections](https://www.flexcompute.com/tidy3d/examples/notebooks/FieldProjections/) · [逐项数据](comparisons/FieldProjections.md) | 1.258e+11 | 一致 | 远场的方向图和投影面上的场（18 图） | 用现在的代码整本重跑（38/38）：18 张图像素差 ≤8.6%；差得最多的是很弱的 Ex 分量（不到 Ez 的 1%） |
| [AbsorbingBoundaryReflection](https://www.flexcompute.com/tidy3d/examples/notebooks/AbsorbingBoundaryReflection/) · [逐项数据](comparisons/AbsorbingBoundaryReflection.md) | 1.265e+11 | 基本一致 | 吸收边界反射回来的模式幅值：20 层时最多差 0.0063，40 层时最多差 0.0071 | 用现在的代码整本重跑（15/15）：5 张图像素差 ≤10.7%；差别来自两侧吸收边界的参数不同 |
| [WaveguidePluginDemonstration](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguidePluginDemonstration/) · [逐项数据](comparisons/WaveguidePluginDemonstration.md) | 1.836e+11 | 基本一致 | 条形波导到脊形波导的过渡损耗：0.065～0.069 / 0.061～0.066 dB | 用现在的代码整本重跑（24/24）：32 个可比数字全部相同，18 张图像素差 ≤3.5%；换成透射功率，相差 0.1%；每个波长取 20、30、40 格时，OpenEM 在 1.55 µm 处是 0.061、0.070、0.069 dB。打印的有效折射率来自 Tidy3D 客户端自带的模式求解器，不经过 OpenEM |
| [Dispersion](https://www.flexcompute.com/tidy3d/examples/notebooks/Dispersion/) · [逐项数据](comparisons/Dispersion.md) | 2.706e+11 | 一致 | 色散介质平板的透射和反射谱（图），两侧都和传输矩阵的结果重合 | 用现在的代码整本重跑（19/19）：7 张图像素差 ≤6.1% |
| [STLImport](https://www.flexcompute.com/tidy3d/examples/notebooks/STLImport/) · [逐项数据](comparisons/STLImport.md) | 3.241e+11 | 一致 | 导入的 STL 几何和场分布（11 图） | 用现在的代码整本重跑（15/15）：11 张图像素差 ≤22.2%；像素差最大的是 Ey，由对称性它应该是零，参考结果里是 1e-6 量级的噪声 |
| [ResonanceFinder](https://www.flexcompute.com/tidy3d/examples/notebooks/ResonanceFinder/) · [逐项数据](comparisons/ResonanceFinder.md) | 3.421e+11 | 一致 | 回音壁模的频率：154.1829 / 154.1804 THz（0.002%），品质因子：2856.3 / 2855.9（0.0%） | 用现在的代码整本重跑（13/13）：26 个可比数字里 8 个差 5% 以上，4 张图像素差 ≤38.6%；差 5% 以上的数来自另外三个谐振峰：两个很弱的峰的幅值和相位、拟合误差，以及一个远超记录时间分辨能力的品质因子（2.7 / 2.1 百万）；像素差最大的那张图只是曲线的颜色不同 |
| [GroupDelayCalculation](https://www.flexcompute.com/tidy3d/examples/notebooks/GroupDelayCalculation/) · [逐项数据](comparisons/GroupDelayCalculation.md) | 6.896e+11 | 一致 | 群延迟：0.1652～0.1658 / 0.1654～0.1660 ps（0.1%） | 用现在的代码整本重跑（14/14）：4 张图像素差 ≤4.2%；其中的模式由 Tidy3D 客户端自带的模式求解器解，介电常数由 OpenEM 算 |
| [MMIMeepBenchmark](https://www.flexcompute.com/tidy3d/examples/notebooks/MMIMeepBenchmark/) · [逐项数据](comparisons/MMIMeepBenchmark.md) | 9.076e+11 | 一致 | 透射谱（图），曲线重合 | 用现在的代码整本重跑（5/5）：2 张图像素差 ≤8.7%；像素差来自图里的文字排版 |
| [Near2FarSphereRCS](https://www.flexcompute.com/tidy3d/examples/notebooks/Near2FarSphereRCS/) · [逐项数据](comparisons/Near2FarSphereRCS.md) | 1.343e+12 | 一致 | 小球的雷达散射截面（图），三条曲线和米氏理论都重合 | 用现在的代码整本重跑（15/15）：3 张图像素差 ≤9.4%；像素差来自图里的文字排版 |
| [FarFieldProjectionNonDecayingField](https://www.flexcompute.com/tidy3d/examples/notebooks/FarFieldProjectionNonDecayingField/) · [逐项数据](comparisons/FarFieldProjectionNonDecayingField.md) | 1.405e+12 | 一致 | 离开结构 10 µm 处的场，仿真截面从 20 µm 逐步加大到 50 µm（最多 4.1 亿格）：每张图的花样和色标范围都相同 | 用现在的代码整本重跑（10/10）：4 张图像素差 ≤27.5% |
| [FullyAnisotropic](https://www.flexcompute.com/tidy3d/examples/notebooks/FullyAnisotropic/) · [逐项数据](comparisons/FullyAnisotropic.md) | 1.424e+12 | 一致 | 同一个各向异性小球换三个朝向，中心频率处的通量应该相等：参考值之间差 1.1%，OpenEM 差 0.7% | 用现在的代码整本重跑（19/19）：5 张图像素差 ≤6.1% |
| [PECSphereRCS](https://www.flexcompute.com/tidy3d/examples/notebooks/PECSphereRCS/) · [逐项数据](comparisons/PECSphereRCS.md) | 1.821e+12 | 一致 | 金属球的单站雷达散射截面（图），两侧都和精确解相符 | 用现在的代码整本重跑（11/11）：2 张图像素差 ≤13.5%；OpenEM 在高频的几个谷底略低；像素差来自坐标轴的刻度文字 |
| [CavityFOM](https://www.flexcompute.com/tidy3d/examples/notebooks/CavityFOM/) · [逐项数据](comparisons/CavityFOM.md) | 1.996e+12 | 一致 | 谐振频率：329.7092 / 329.6918 THz（0.005%）<br>品质因子：94,922 / 96,152（1.3%）<br>珀塞尔因子：9173 / 9275（1.1%）<br>模式体积：0.79 / 0.79 | 用现在的代码整本重跑（14/14）：15 个可比数字里 1 个差 5% 以上，3 张图像素差 ≤4.9%；差 5% 以上的那个数是拟合误差。把网格加密一倍，OpenEM 的谐振频率移动 0.056%，比两侧的差大十倍 |
| [PlasmonicNanoparticle](https://www.flexcompute.com/tidy3d/examples/notebooks/PlasmonicNanoparticle/) · [逐项数据](comparisons/PlasmonicNanoparticle.md) | 3.461e+12 | 一致 | 散射、吸收和前向散射的功率谱（图）：形状和参考的曲线相同，散射功率的峰值差约 1%，和 Mie 理论的差别也相同 | 用现在的代码整本重跑（13/13）：6 张图像素差 ≤17.3%；原先运行结束得太早；换了停止判据以后重算。像素差最大的是场图里 Ey 那一格：由对称性它应该等于零，两侧画出来的都是舍入误差 |
| [GDSExport](https://www.flexcompute.com/tidy3d/examples/notebooks/GDSExport/) · [逐项数据](comparisons/GDSExport.md) | 9.002e+12 | 一致 | 导出的 GDS 几何（3 图），逐像素相同 | 用现在的代码整本重跑（14/14）：3 张图逐像素相同；这一本只画几何、导出文件 |

## Example Library（案例库）（69 本）

| 例子 | 计算量（格×步） | 判定 | 结论量（参考 / OpenEM，相对差） | 备注 |
|---|---:|---|---|---|
| [DistributedBraggReflectorCavity](https://www.flexcompute.com/tidy3d/examples/notebooks/DistributedBraggReflectorCavity/) · [逐项数据](comparisons/DistributedBraggReflectorCavity.md) | 7.790e+06 | 基本一致 | 反射带的归一化带宽：0.32 / 0.32<br>腔里的场（中心频率处）：175 / 286，传输矩阵的精确值 471 | 用现在的代码整本重跑（14/14）：1 个可比数字全部相同，4 张图像素差 ≤8.2%；各周期数的反射谱重合。腔的谱线宽度只有中心频率的 0.056%，网格让它移动了 0.02% 到 0.04%，所以正好在中心频率上的读数两侧都不准 |
| [Bandstructure](https://www.flexcompute.com/tidy3d/examples/notebooks/Bandstructure/) · [逐项数据](comparisons/Bandstructure.md) | 3.331e+08 | 一致 | 第一个谐振频率：2.559e13 / 2.556e13 Hz（0.1%），能带图相同 | 用现在的代码整本重跑（16/16）：37 个可比数字里 14 个差 5% 以上，5 张图像素差 ≤5.0%；差 5% 以上的数来自谐振查找工具打印的品质因子、幅值、相位和拟合误差；品质因子 693,000 和 643,000 都远远超出记录时间能分辨的范围 |
| [EffectiveIndexApproximation](https://www.flexcompute.com/tidy3d/examples/notebooks/EffectiveIndexApproximation/) · [逐项数据](comparisons/EffectiveIndexApproximation.md) | 5.082e+08 | 一致 | 三维仿真的平均自由谱宽：21.08 / 21.00 nm（0.4%）<br>二维和三维的差：2.50 / 2.42 nm（3.3%） | 用现在的代码整本重跑（23/23）：3 个可比数字最大差 3.3%，10 张图像素差 ≤5.7%；光谱每 0.33 nm 取一个点，差别在取样精度以内 |
| [GradientMetasurfaceReflector](https://www.flexcompute.com/tidy3d/examples/notebooks/GradientMetasurfaceReflector/) · [逐项数据](comparisons/GradientMetasurfaceReflector.md) | 1.264e+09 | 基本一致 | 反射率最低处（长度 0.13 µm）：0.873 / 0.842（3.6%）；反射相位在整个范围内相同 | 用现在的代码整本重跑（24/24）：5 张图像素差 ≤1.1%；网格加密到 3 倍，OpenEM 的谷底是 0.804。长度 0.04 µm 处，参考求解器较新版本的数据文件是 0.9759，OpenEM 是 0.9765，原图上约 0.981，所以有一部分是参考版本之间的差别 |
| [BilayerSiNSiGC](https://www.flexcompute.com/tidy3d/examples/notebooks/BilayerSiNSiGC/) · [逐项数据](comparisons/BilayerSiNSiGC.md) | 2.275e+09 | 基本一致 | 优化结束时的目标值：0.8139 / 0.8126（0.2%）<br>最好的耦合损耗：−1.371 / −1.355 dB（1.2%） | 用现在的代码整本重跑（29/29）：318 个可比数字里 16 个差 5% 以上，10 张图像素差 ≤4.0%；差 5% 以上的数来自一处并列：第一轮扫描里，光纤位置 4.9 µm 和 5.0 µm 的结果只差 0.0001 dB，两侧各选了一个；都用 5.0 µm 时，耦合损耗是 −1.3714 / −1.3709 dB |
| [HighQSi](https://www.flexcompute.com/tidy3d/examples/notebooks/HighQSi/) · [逐项数据](comparisons/HighQSi.md) | 2.403e+09 | 基本一致 | 两个偏移量（0 和 20 nm）下的透射谱（图），谱线位置一致，窄峰的深度最多差 0.07 | 用现在的代码整本重跑（12/12）：2 张图像素差 ≤3.4%；notebook 设的运行时间不够长，谱线还没有衰减完仿真就结束了，两侧都是这样；峰的深度随运行时间变 |
| [GratingCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/) · [逐项数据](comparisons/GratingCoupler.md) | 2.974e+09 | 一致 | 二维仿真里扫描得到的最高耦合效率：56.21% / 56.24%（0.1%），光栅周期 608 / 608 nm<br>三维仿真的耦合效率谱（图），最高处都约 −4.2 dB | 用现在的代码整本重跑（19/19）：3 个可比数字里 1 个差 5% 以上，4 张图像素差 ≤0.8%；差 5% 以上的数是最佳光源位置 3.8 / 3.6 µm：扫描每 0.2 µm 一个点，相邻两点的效率几乎相同 |
| [HighQGe](https://www.flexcompute.com/tidy3d/examples/notebooks/HighQGe/) · [逐项数据](comparisons/HighQGe.md) | 3.153e+09 | 基本一致 | 10.81 µm 处窄峰的透射：约 0.89 / 0.884 | 用现在的代码整本重跑（12/12）：2 张图像素差 ≤1.6%；9.58 µm 处还有一条更窄的线，宽度比取样间隔还小，OpenEM 的读数随运行时间在 0.12～0.25 之间变，参考值约 0.28，两侧都没有算准 |
| [GrapheneMetamaterial](https://www.flexcompute.com/tidy3d/examples/notebooks/GrapheneMetamaterial/) · [逐项数据](comparisons/GrapheneMetamaterial.md) | 6.032e+09 | 一致 | 四个费米能级的吸收谱（图），曲线重合 | 用现在的代码整本重跑（18/18）：5 张图像素差 ≤3.1%；单独重算存档里的仿真，吸收率差 0.0002 |
| [HexagonalLatticeBands](https://www.flexcompute.com/tidy3d/examples/notebooks/HexagonalLatticeBands/) · [逐项数据](comparisons/HexagonalLatticeBands.md) | 6.575e+09 | 一致 | 六角晶格的能带图 | 用现在的代码整本重跑（12/12）：20 个可比数字全部相同，5 张图像素差 ≤1.4%；只有光锥线附近的个别点不同 |
| [MicrowaveFrequencySelectiveSurface](https://www.flexcompute.com/tidy3d/examples/notebooks/MicrowaveFrequencySelectiveSurface/) · [逐项数据](comparisons/MicrowaveFrequencySelectiveSurface.md) | 7.529e+09 | 一致 | S21 的零点：11.958 / 11.878 GHz（0.7%） | 用现在的代码整本重跑（13/13）：3 张图像素差 ≤2.6%；网格加密到 6 倍，OpenEM 的零点停在 12.04 GHz，两侧都偏低 |
| [ScaleInvariantWaveguide](https://www.flexcompute.com/tidy3d/examples/notebooks/ScaleInvariantWaveguide/) · [逐项数据](comparisons/ScaleInvariantWaveguide.md) | 7.821e+09 | 一致 | 六个厚度的有效折射率和模式场分布（7 图） | 用现在的代码整本重跑（13/13）：7 张图像素差 ≤19.7%；像素差来自子图的排布。这一本只解模式，用的是 Tidy3D 客户端自带的模式求解器，介电常数由 OpenEM 算 |
| [BiosensorGrating](https://www.flexcompute.com/tidy3d/examples/notebooks/BiosensorGrating/) · [逐项数据](comparisons/BiosensorGrating.md) | 1.034e+10 | 基本一致 | 谐振波长：约 832 nm，相差 0.3 nm（0.04%） | 用现在的代码整本重跑（8/8）：3 张图像素差 ≤8.6%；谐振峰很窄，所以在标出的那个波长上，场强差 8% |
| [ParticleSwarmOptimizedPBS](https://www.flexcompute.com/tidy3d/examples/notebooks/ParticleSwarmOptimizedPBS/) · [逐项数据](comparisons/ParticleSwarmOptimizedPBS.md) | 1.063e+10 | 轨迹差异 | 同一个设计（参考搜到的最好的那个）的目标值：1.619 / 1.610（0.5%） | 用现在的代码整本重跑（19/19）：19 个可比数字里 7 个差 5% 以上，6 张图像素差 ≤12.5%；随机搜索，两侧停在不同的设计上，差 5% 以上的数都是设计的尺寸 |
| [GeneticAlgorithmReflector](https://www.flexcompute.com/tidy3d/examples/notebooks/GeneticAlgorithmReflector/) · [逐项数据](comparisons/GeneticAlgorithmReflector.md) | 1.418e+10 | 轨迹差异 | 同一个设计（参考搜到的最好的那个）的反射率：0.867 / 0.865（0.2%） | 用现在的代码整本重跑（17/17）：589 个可比数字里 108 个差 5% 以上，5 张图像素差 ≤5.9%；随机搜索，两侧停在不同的设计上，搜到的最好反射率是 0.867 / 0.900；差 5% 以上的数都是每个设计的编号和各像素取 0 还是取 1 |
| [OpticalSwitchDBS](https://www.flexcompute.com/tidy3d/examples/notebooks/OpticalSwitchDBS/) · [逐项数据](comparisons/OpticalSwitchDBS.md) | 1.522e+10 | 一致 | 搜索结束时的目标值：0.927 / 0.930（0.3%），两侧每一步翻转的都一样<br>关断状态的透射：−23.3～−24.5 / −24.0～−25.3 dB | 用现在的代码整本重跑（18/18）：25 个可比数字最大差 0.7%，5 张图像素差 ≤14.4%；像素差最大的那张是结构图，只有画法不同 |
| [BroadbandDirectionalCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/BroadbandDirectionalCoupler/) · [逐项数据](comparisons/BroadbandDirectionalCoupler.md) | 1.764e+10 | 一致 | 输出口的功率谱（图），整条曲线最多差 0.009 | 用现在的代码整本重跑（25/25）：4 个可比数字全部相同，13 张图像素差 ≤1.5%；差别比网格的影响小：每个波长取 15、20、25、30 格时，OpenEM 在 1.55 µm 处是 0.503、0.521、0.492、0.493。打印的 4 个有效折射率来自 Tidy3D 客户端自带的模式求解器，不经过 OpenEM |
| [VerticalGratingCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/VerticalGratingCoupler/) · [逐项数据](comparisons/VerticalGratingCoupler.md) | 2.506e+10 | 轨迹差异 | 同一个设计，频带里的耦合效率，最大：0.2915 / 0.2919（0.1%），平均：0.0780 / 0.0775（0.6%） | 用现在的代码整本重跑（12/12）：4 张图像素差 ≤12.4%；贝叶斯搜索是随机的，两侧停在不同的设计上，最好的耦合是 −1.45 / −1.9 dB |
| [SbendCMAES](https://www.flexcompute.com/tidy3d/examples/notebooks/SbendCMAES/) · [逐项数据](comparisons/SbendCMAES.md) | 2.846e+10 | 一致 | 搜索结束时的目标值：0.040 / 0.041（2.5%） | 用现在的代码整本重跑（18/18）：23 个可比数字最大差 2.5%，5 张图像素差 ≤6.3%；每一代的最好值都差 2.5% 以内 |
| [DisorderedPlasmonicColor](https://www.flexcompute.com/tidy3d/examples/notebooks/DisorderedPlasmonicColor/) · [逐项数据](comparisons/DisorderedPlasmonicColor.md) | 3.369e+10 | 一致 | 反射谱和算出的颜色（图） | 用现在的代码整本重跑（15/15）：1 个可比数字全部相同，4 张图像素差 ≤3.8%；无序排列用的是同一个随机种子 |
| [PhotonicSpinSelector](https://www.flexcompute.com/tidy3d/examples/notebooks/PhotonicSpinSelector/) · [逐项数据](comparisons/PhotonicSpinSelector.md) | 5.932e+10 | 轨迹差异 | 搜索结束时的目标值：0.9961 / 0.9954（0.1%） | 用现在的代码整本重跑（17/17）：55 个可比数字里 6 个差 5% 以上，4 张图像素差 ≤26.2%；随机选出的 20 个起点里，两侧最好的是同一个：0.3477 / 0.3364（3.2%）；之后翻转的像素不同，差 5% 以上的数都是像素的编号 |
| [DirectionalScatteringNanodisks](https://www.flexcompute.com/tidy3d/examples/notebooks/DirectionalScatteringNanodisks/) · [逐项数据](comparisons/DirectionalScatteringNanodisks.md) | 5.978e+10 | 一致 | 前向和后向散射随尺寸的变化（二维图） | 用现在的代码整本重跑（16/16）：3 张图像素差 ≤1.9%；单独重算存档里的仿真，透射最多差 0.016 |
| [EulerWaveguideBend](https://www.flexcompute.com/tidy3d/examples/notebooks/EulerWaveguideBend/) · [逐项数据](comparisons/EulerWaveguideBend.md) | 7.091e+10 | 基本一致 | 1.55 µm 处的弯曲损耗，圆弧：0.018 / 0.021 dB，欧拉弯：0.006 / 0.010 dB | 用现在的代码整本重跑（19/19）：7 张图像素差 ≤3.3%；换成透射功率，相差不到 0.1%；场强分布一致 |
| [AllDielectricStructuralColor](https://www.flexcompute.com/tidy3d/examples/notebooks/AllDielectricStructuralColor/) · [逐项数据](comparisons/AllDielectricStructuralColor.md) | 1.153e+11 | 基本一致 | 11 个周期的反射峰：峰值差 ≤0.6%，峰的位置差 ≤2 nm（取样间隔） | 用现在的代码整本重跑（14/14）：129 个可比数字里 12 个差 5% 以上，2 张图像素差 ≤9.9%；差 5% 以上的数都在 400～408 nm，反射率在 0.01 左右；拿每个波长 120 格的结果作标准，那里 OpenEM 平均差 0.0055，参考值平均差 0.0087 |
| [YJunction](https://www.flexcompute.com/tidy3d/examples/notebooks/YJunction/) · [逐项数据](comparisons/YJunction.md) | 1.291e+11 | 一致 | 输出模式的功率，101 个波长上最多差 0.0001，例如 0.4731、0.4849、0.4825 / 0.4732、0.4850、0.4827 | 没有用现在的代码整本重跑：它依赖的 photonforge 需要密钥；这里的数来自用现在的代码单独重算存档里的仿真，逐项数据是 2026 年 9 月整本跑的那次 |
| [PlasmonicYagiUdaNanoantenna](https://www.flexcompute.com/tidy3d/examples/notebooks/PlasmonicYagiUdaNanoantenna/) · [逐项数据](comparisons/PlasmonicYagiUdaNanoantenna.md) | 1.496e+11 | 一致 | 远场的方向图和近场分布（7 图） | 用现在的代码整本重跑（17/17）：7 张图像素差 ≤14.1%；像素差最大的那张图少画了一个文字标签 |
| [PlasmonicNanorodArray](https://www.flexcompute.com/tidy3d/examples/notebooks/PlasmonicNanorodArray/) · [逐项数据](comparisons/PlasmonicNanorodArray.md) | 1.589e+11 | 一致 | 入射场强：212.83 / 212.83 V/µm；五个波长的场分布一致 | 用现在的代码整本重跑（17/17）：1 个可比数字全部相同，4 张图像素差 ≤20.7%；像素差来自子图的宽度和色标的位置 |
| [NonHermitianMetagratings](https://www.flexcompute.com/tidy3d/examples/notebooks/NonHermitianMetagratings/) · [逐项数据](comparisons/NonHermitianMetagratings.md) | 1.609e+11 | 一致 | 光栅里的激发系数 C_exc：0.9816 / 0.9778（0.4%） | 用现在的代码整本重跑（18/18）：1 个可比数字最大差 0.4%，6 张图像素差 ≤11.8%；五张场图的像素差来自色标旁的文字和光源的边缘 |
| [OpticalLuneburgLens](https://www.flexcompute.com/tidy3d/examples/notebooks/OpticalLuneburgLens/) · [逐项数据](comparisons/OpticalLuneburgLens.md) | 1.654e+11 | 一致 | 焦点附近的场强分布（图） | 用现在的代码整本重跑（24/24）：9 张图像素差 ≤2.9% |
| [MultipoleExpansion](https://www.flexcompute.com/tidy3d/examples/notebooks/MultipoleExpansion/) · [逐项数据](comparisons/MultipoleExpansion.md) | 1.808e+11 | 一致 | 四个多极分量的散射谱（图），两侧都和解析解重合 | 用现在的代码整本重跑（11/11）：8 个可比数字全部相同，5 张图像素差 ≤1.9%；打印出来的数字只是进度 |
| [WaveguideGratingAntenna](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideGratingAntenna/) · [逐项数据](comparisons/WaveguideGratingAntenna.md) | 1.859e+11 | 一致 | 最佳的光栅错位：170 / 170 nm；向下辐射的最小值：0.0023 / 0.0026 | 用现在的代码整本重跑（15/15）：1 个可比数字全部相同，3 张图像素差 ≤1.6% |
| [TunableChiralMetasurface](https://www.flexcompute.com/tidy3d/examples/notebooks/TunableChiralMetasurface/) · [逐项数据](comparisons/TunableChiralMetasurface.md) | 2.000e+11 | 一致 | 结晶态薄膜的吸收峰：0.8522 / 0.8528（0.1%） | 用现在的代码整本重跑（16/16）：7 张图像素差 ≤4.3%；材料参数由 Tidy3D 客户端现场拟合，每次运行略有不同；换成同一组参数，2～3 µm 内吸收率最多差 0.0033 |
| [MMIPowerSplitter2x2](https://www.flexcompute.com/tidy3d/examples/notebooks/MMIPowerSplitter2x2/) · [逐项数据](comparisons/MMIPowerSplitter2x2.md) | 2.005e+11 | 一致 | 两个输出口的功率最多差 0.0005；平均分光比 0.50，平均总功率 0.869 | 没有用现在的代码整本重跑：它依赖的 photonforge 需要密钥；这里的数来自用现在的代码单独重算存档里的仿真，逐项数据是 2026 年 9 月整本跑的那次 |
| [MetasurfaceBIC](https://www.flexcompute.com/tidy3d/examples/notebooks/MetasurfaceBIC/) · [逐项数据](comparisons/MetasurfaceBIC.md) | 2.206e+11 | 一致 | 不同入射角下的透射图，两条共振线的位置和走向相同 | 用现在的代码整本重跑（15/15）：4 张图像素差 ≤1.9% |
| [StripToSlotConverters](https://www.flexcompute.com/tidy3d/examples/notebooks/StripToSlotConverters/) · [逐项数据](comparisons/StripToSlotConverters.md) | 4.456e+11 | 一致 | 转换效率谱和场分布（12 图） | 用现在的代码整本重跑（24/24）：12 张图像素差 ≤9.3% |
| [MaxwellStressTensor](https://www.flexcompute.com/tidy3d/examples/notebooks/MaxwellStressTensor/) · [逐项数据](comparisons/MaxwellStressTensor.md) | 5.199e+11 | 一致 | 麦克斯韦应力和粒子受力（4 图），曲线重合 | 用现在的代码整本重跑（15/15）：5 个可比数字全部相同，4 张图像素差 ≤0.4%；打印出来的数字只是步数 |
| [PhaseChangeAntennas](https://www.flexcompute.com/tidy3d/examples/notebooks/PhaseChangeAntennas/) · [逐项数据](comparisons/PhaseChangeAntennas.md) | 5.786e+11 | 一致 | 8 个天线的一级衍射相位：最多差 1.7°，例如天线 2 是 107.1° / 105.7°（1.3%） | 用现在的代码整本重跑（16/16）：14 个可比数字最大差 1.7%，4 张图像素差 ≤26.6%；场图的像素差来自吸收边界里的取样点 |
| [8ChannelDemultiplexer](https://www.flexcompute.com/tidy3d/examples/notebooks/8ChannelDemultiplexer/) · [逐项数据](comparisons/8ChannelDemultiplexer.md) | 6.056e+11 | 一致 | 总线波导里的功率最多差 0.0014 | 模式折射率随宽度变化的两张图不一致，是参考值偏大：宽 2.5 µm 时参考值是 2.88（TE0）和 2.13（TM0），超过了同样厚度、无限宽的薄膜的精确值 2.851 和 2.053，而窄条的折射率不可能比它大；OpenEM 是 2.83 和 2.04。没有用现在的代码整本重跑：它依赖的 photonforge 需要密钥；这里的数来自用现在的代码单独重算存档里的仿真，逐项数据是 2026 年 9 月整本跑的那次 |
| [SWGBroadbandPolarizer](https://www.flexcompute.com/tidy3d/examples/notebooks/SWGBroadbandPolarizer/) · [逐项数据](comparisons/SWGBroadbandPolarizer.md) | 6.696e+11 | 一致 | TE 和 TM 的透射谱（图），曲线重合；场分布一致 | 用现在的代码整本重跑（21/21）：7 张图像素差 ≤13.1%；像素差来自场图的坐标文字 |
| [90OpticalHybrid](https://www.flexcompute.com/tidy3d/examples/notebooks/90OpticalHybrid/) · [逐项数据](comparisons/90OpticalHybrid.md) | 7.347e+11 | 一致 | 四路输出的插入损耗、共模抑制比和不平衡度（10 图） | 用现在的代码整本重跑（23/23）：10 张图像素差 ≤1.2% |
| [AnisotropicMetamaterialBroadbandPBS](https://www.flexcompute.com/tidy3d/examples/notebooks/AnisotropicMetamaterialBroadbandPBS/) · [逐项数据](comparisons/AnisotropicMetamaterialBroadbandPBS.md) | 7.679e+11 | 基本一致 | TM 的耦合长度：6.95 / 6.94 µm（0.1%）<br>TM 消光比的最大值：40.5 / 38 dB | 用现在的代码整本重跑（20/20）：2 个可比数字最大差 0.4%，8 张图像素差 ≤2.0%；消光比取决于留在另一个口里的不到 0.1% 的功率；两侧的透射最多差 0.005 |
| [SiliconToPlasmonicCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/SiliconToPlasmonicCoupler/) · [逐项数据](comparisons/SiliconToPlasmonicCoupler.md) | 9.104e+11 | 轨迹差异 | 第一个设计的透射率：12.83% / 12.82%（0.1%）<br>参考的最佳设计，频带里的透射率最多差 0.007 | 用现在的代码整本重跑（13/13）：3 个可比数字全部相同，5 张图像素差 ≤15.9%；随机搜索停在不同的设计上，最佳透射率 0.401 / 0.371：参考用的优化器把参数按字母顺序排，我们这边按写出来的顺序排，同一串随机数就成了不同的设计；按字母顺序排，搜到的是 0.398 |
| [WaveguideToRingCoupling](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideToRingCoupling/) · [逐项数据](comparisons/WaveguideToRingCoupling.md) | 1.097e+12 | 基本一致 | 几种边界处理之间，透射功率的最大差：直通口 4.9e-5 / 0.7e-5，下载口 3.1e-5 / 1.6e-5，都接近零 | 用现在的代码整本重跑（21/21）：5 个可比数字里 5 个差 5% 以上，6 张图像素差 ≤19.7%；透射谱一致。第 12 号单元故意演示结构伸进吸收边界时的发散：参考的场强到 1e15，OpenEM 没有发散 |
| [QMRSMetasurface](https://www.flexcompute.com/tidy3d/examples/notebooks/QMRSMetasurface/) · [逐项数据](comparisons/QMRSMetasurface.md) | 1.110e+12 | 一致 | 几十种几何尺寸和折射率下的吸收谱（4 图），曲线重合；两个共振峰在 0.86 和 0.97 eV | 用现在的代码整本重跑（15/15）：7 张图像素差 ≤51.9%；两侧的图片尺寸不同，像素差不说明问题，图是放到同样大小以后并排看的；每个波长取 25 格的那条参考曲线，比它自己的其他几条低 0.06（0.925 eV 处 0.10，其余都是 0.16），OpenEM 的几条是一致的 |
| [BistablePCCavity](https://www.flexcompute.com/tidy3d/examples/notebooks/BistablePCCavity/) · [逐项数据](comparisons/BistablePCCavity.md) | 1.304e+12 | 一致 | 谐振频率 [Hz]：1.09084e14 / 1.09070e14（0.01%）<br>品质因子：3658 / 3630（0.8%）<br>失谐频率处的透射：0.4376 / 0.4383（0.2%） | 非线性（克尔）介质，用现在的代码整本跑完（29/29）：两个稳态的输出功率差 1%～2%；两张场快照取在同一载波相位时平均像素差 <0.1%，10 张图像素差 ≤9.0% |
| [MIMResonator](https://www.flexcompute.com/tidy3d/examples/notebooks/MIMResonator/) · [逐项数据](comparisons/MIMResonator.md) | 1.390e+12 | 一致 | 红、绿、蓝三个结构的透射谱：最多差 0.004 | 用现在的代码整本重跑（10/10）：3 张图像素差 ≤3.7% |
| [FreeFormCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/FreeFormCoupler/) · [逐项数据](comparisons/FreeFormCoupler.md) | 1.423e+12 | 一致 | 各个间距下的耦合效率谱（图），场分布 | 用现在的代码整本重跑（11/11）：3 张图像素差 ≤4.3%；耦合器是 2184 个三角形组成的曲面，六个仿真各有 1.4 亿多个网格 |
| [EdgeCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/EdgeCoupler/) · [逐项数据](comparisons/EdgeCoupler.md) | 1.454e+12 | 一致 | 三种锥形的耦合效率谱（图），相差约 0.03 dB（0.7%）：单独重算存档里的仿真，频带平均 0.7705 / 0.7658 | 用现在的代码整本重跑（22/22）：8 张图像素差 ≤3.1%；差别来自网格：加密到 2 倍时 OpenEM 是 0.7732 |
| [WaveguideCrossing](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideCrossing/) · [逐项数据](comparisons/WaveguideCrossing.md) | 1.583e+12 | 一致 | 直通端的透射最多差 0.03%，串扰在 101 个波长上最多差 2.3% | 用现在的代码整本重跑（11/11）：3 张图像素差 ≤1.1%；原先运行结束得太早，串扰曲线上的起伏没有出来；换了停止判据以后重算 |
| [WaveguideSizeConverter](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideSizeConverter/) · [逐项数据](comparisons/WaveguideSizeConverter.md) | 1.604e+12 | 一致 | 插入损耗和各模式的功率占比（12 图） | 用现在的代码整本重跑（26/26）：12 张图像素差 ≤1.8% |
| [SWGWaveguideCrossing](https://www.flexcompute.com/tidy3d/examples/notebooks/SWGWaveguideCrossing/) · [逐项数据](comparisons/SWGWaveguideCrossing.md) | 1.895e+12 | 基本一致 | 直通损耗，TE0：0.269 / 0.268 dB，TE1：0.343 / 0.338 dB，TE2：0.436 / 0.444 dB<br>串扰，TE0：−48.6 / −53.2 dB，TE1：−44.8 / −45.7 dB，TE2：−37.7 / −37.4 dB | 用现在的代码整本重跑（21/21）：8 个可比数字里 1 个差 5% 以上，3 张图像素差 ≤6.3%；TE0 的串扰只有功率的十万分之一，随网格变：每个波长取 20、25、30 格时，OpenEM 是 −53、−56、−55 dB |
| [TopoQuantumPhC](https://www.flexcompute.com/tidy3d/examples/notebooks/TopoQuantumPhC/) · [逐项数据](comparisons/TopoQuantumPhC.md) | 2.079e+12 | 基本一致 | 两个方向流过的功率之比（峰值处）：22.0 / 18.8（15%） | 用现在的代码整本重跑（13/13）：6 张图像素差 ≤14.8%；场分布一致。功率之比没有收敛，随网格变：每个波长取 20、26、32 格时，OpenEM 是 18.8、21.3、22.4 |
| [PolarizationSplitterRotator](https://www.flexcompute.com/tidy3d/examples/notebooks/PolarizationSplitterRotator/) · [逐项数据](comparisons/PolarizationSplitterRotator.md) | 2.227e+12 | 一致 | 各模式的透射谱和场分布（7 图） | 用现在的代码整本重跑（15/15）：7 张图像素差 ≤2.8% |
| [NanobeamCavity](https://www.flexcompute.com/tidy3d/examples/notebooks/NanobeamCavity/) · [逐项数据](comparisons/NanobeamCavity.md) | 2.462e+12 | 基本一致 | 谐振波长：1544.320 / 1544.329 nm（0.0005%）<br>模式体积 [(λ/n)³]：0.38 / 0.39<br>品质因子（由场的衰减算）：7.9 / 5.9 百万（25%），对称仿真：3.73 / 3.68 百万（1.4%） | 用现在的代码整本重跑（26/26）：29 个可比数字里 10 个差 5% 以上，7 张图像素差 ≤0.6%；由各方向的通量算出的品质因子差 19%～25%：notebook 只对 0.97 个周期取平均，这个读数本身不稳定，参考结果自己的两种算法也差 2.3 倍 |
| [MoS2Waveguide](https://www.flexcompute.com/tidy3d/examples/notebooks/MoS2Waveguide/) · [逐项数据](comparisons/MoS2Waveguide.md) | 2.541e+12 | 基本一致 | 导波向两侧衰减的快慢：0.53～0.61（光源附近）/ 0.465～0.469 每 µm，解析值 0.466 | 用现在的代码整本重跑（14/14）：6 张图像素差 ≤6.3%；模式的有效折射率由 Tidy3D 客户端自带的求解器解，两侧相同；参考结果的光源除了导波还激发了别的场，所以光源附近的波窄一些，场强图有 6.2% 的像素不同 |
| [90BendPolarizationSplitterRotator](https://www.flexcompute.com/tidy3d/examples/notebooks/90BendPolarizationSplitterRotator/) · [逐项数据](comparisons/90BendPolarizationSplitterRotator.md) | 2.606e+12 | 一致 | 两种偏振的透射谱和场分布（11 图） | 用现在的代码整本重跑（21/21）：11 张图像素差 ≤12.0%；像素差来自图里的文字排版 |
| [BraggGratings](https://www.flexcompute.com/tidy3d/examples/notebooks/BraggGratings/) · [逐项数据](comparisons/BraggGratings.md) | 2.904e+12 | 一致 | 反射带的位置：约 1532 nm，相差约 1 nm（0.07%） | 用现在的代码整本重跑（8/8）：3 张图像素差 ≤10.2%；像素差来自反射带的这点移动 |
| [MMI1x4](https://www.flexcompute.com/tidy3d/examples/notebooks/MMI1x4/) · [逐项数据](comparisons/MMI1x4.md) | 3.114e+12 | 一致 | 附加损耗：0.40 和 0.15 / 0.38 和 0.13 dB | 用现在的代码整本重跑（16/16）：9 张图像素差 ≤2.1%；换成功率，相差 0.5% 以内 |
| [BullseyeCavityPSO](https://www.flexcompute.com/tidy3d/examples/notebooks/BullseyeCavityPSO/) · [逐项数据](comparisons/BullseyeCavityPSO.md) | 3.420e+12 | 一致 | 参考搜到的最好设计，最大耦合效率：0.3317 / 0.3311（0.2%），都在 0.762 µm<br>搜索的第 4 步，目标值：−0.227 / −0.232（2%） | 粒子群搜索一共 15 步，每步 5 个仿真，要六个多小时，现在的代码只跑了前 4 步和参考搜到的最好设计；逐项数据是 2026 年 9 月整本跑的那次 |
| [ZonePlateFieldProjection](https://www.flexcompute.com/tidy3d/examples/notebooks/ZonePlateFieldProjection/) · [逐项数据](comparisons/ZonePlateFieldProjection.md) | 3.884e+12 | 一致 | 焦面上投影出的场（4 图） | 用现在的代码整本重跑（14/14）：4 张图像素差 ≤2.0% |
| [Metalens](https://www.flexcompute.com/tidy3d/examples/notebooks/Metalens/) · [逐项数据](comparisons/Metalens.md) | 5.453e+12 | 基本一致 | 聚焦功率，优化前：120.3 / 123.4（2.6%），优化后：128.5 / 131.7（2.5%）<br>第 1 步的梯度范数：7.186 / 7.339（2.1%），梯度方向的余弦 0.9990 | 用现在的代码整本重跑（28/28）：620 个可比数字里 293 个差 5% 以上，40 张图像素差 ≤2.6%；30 步的目标值都差 2.5%～2.7%；差 5% 以上的数里有 283 个是梯度向量单独的分量。聚焦功率随网格变：每个波长取 20、24、28 格时，OpenEM 是 123.4、135.6、148.4 |
| [PhotonicCrystalWaveguidePolarizationFilter](https://www.flexcompute.com/tidy3d/examples/notebooks/PhotonicCrystalWaveguidePolarizationFilter/) · [逐项数据](comparisons/PhotonicCrystalWaveguidePolarizationFilter.md) | 5.584e+12 | 一致 | TE 和 TM 的透射谱（图），曲线重合 | 用现在的代码整本重跑（16/16）：5 张图像素差 ≤0.4% |
| [VortexMetasurface](https://www.flexcompute.com/tidy3d/examples/notebooks/VortexMetasurface/) · [逐项数据](comparisons/VortexMetasurface.md) | 7.045e+12 | 一致 | 涡旋光的相位和场强分布（5 图） | 用现在的代码整本重跑（14/14）：5 张图像素差 ≤0.6% |
| [DielectricMetasurfaceAbsorber](https://www.flexcompute.com/tidy3d/examples/notebooks/DielectricMetasurfaceAbsorber/) · [逐项数据](comparisons/DielectricMetasurfaceAbsorber.md) | 1.063e+13 | 一致 | 吸收谱（图），场强分布 | 用现在的代码整本重跑（17/17）：7 张图像素差 ≤8.3%；单独重算存档里的仿真，吸收率最多差 0.005 |
| [OptimizedL3](https://www.flexcompute.com/tidy3d/examples/notebooks/OptimizedL3/) · [逐项数据](comparisons/OptimizedL3.md) | 1.436e+13 | 基本一致 | 谐振频率：191.7742 / 191.7858 THz（0.006%）<br>品质因子：886,594 / 932,698（5.2%） | 用现在的代码整本重跑（14/14）：6 个可比数字里 2 个差 5% 以上，5 张图像素差 ≤56.9%；差得最多的数是拟合误差。场监视器的频率取在参考的谐振峰上，和 OpenEM 的谐振峰差 11.7 GHz，比线宽大得多，所以 notebook 里的场和远场差 51% 和 30%；监视器放到 OpenEM 自己的谐振峰上，差 2% 和 2.4% |
| [RingResonator](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/) · [逐项数据](comparisons/RingResonator.md) | 1.942e+13 | 一致 | 五个谐振波长：1.51252、1.52951、1.54690、1.56468、1.58288 / 1.51277、1.52973、1.54707、1.56481、1.58296 µm（最多差 0.00025 µm） | 用现在的代码整本重跑（14/14）：3 张图像素差 ≤12.7%；分贝图里谷底的深浅不同，所以像素差大一些 |
| [THzDemultiplexerFilter](https://www.flexcompute.com/tidy3d/examples/notebooks/THzDemultiplexerFilter/) · [逐项数据](comparisons/THzDemultiplexerFilter.md) | 2.318e+13 | 一致 | 直通口和下载口的透射谱（图），场分布 | 用现在的代码整本重跑（12/12）：5 张图像素差 ≤8.8%；第 6 号单元的模式由 Tidy3D 客户端自带的求解器解，不经过 OpenEM |
| [NanostructuredBoronNitride](https://www.flexcompute.com/tidy3d/examples/notebooks/NanostructuredBoronNitride/) · [逐项数据](comparisons/NanostructuredBoronNitride.md) | 2.669e+13 | 一致 | 声子极化激元的场分布（图） | 用现在的代码整本重跑（15/15）：5 张图像素差 ≤9.3%；色标截在 3000，中心处更强的场没有比 |
| [BilevelPSR](https://www.flexcompute.com/tidy3d/examples/notebooks/BilevelPSR/) · [逐项数据](comparisons/BilevelPSR.md) | 5.087e+13 | 基本一致 | TE0 输入时，下面那根波导里的 TE 串扰：−33～−29 dB / −53～−42 dB；模式、场分布和直通功率一致 | 用现在的代码整本重跑（19/19）：10 张图像素差 ≤14.1%；串扰主要来自网格：前面 100 µm 的锥形波导左右对称，精确值是零。单独算这一段，网格线也左右对称时，OpenEM 的结果低于 −120 dB；用 notebook 的网格，线的位置左右不对称，结果是 −48 dB |

## Inverse Design（逆设计）（26 本）

| 例子 | 计算量（格×步） | 判定 | 结论量（参考 / OpenEM，相对差） | 备注 |
|---|---:|---|---|---|
| [Autograd30ParallelAdjoint](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd30ParallelAdjoint/) · [逐项数据](comparisons/Autograd30ParallelAdjoint.md) | 3.519e+08 | 一致 | 目标值：0.3893 / 0.3893（0.0%），两种伴随算法都是这样 | 用现在的代码整本重跑（11/11）：3 个可比数字全部相同，1 张图逐像素相同 |
| [Autograd5BoundaryGradients](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd5BoundaryGradients/) · [逐项数据](comparisons/Autograd5BoundaryGradients.md) | 8.283e+08 | 轨迹差异 | 优化结束时的目标值：0.9971 / 0.9959（0.1%）<br>初始目标值：0.7219 / 0.7213（0.1%），梯度范数：1.229 / 1.227（0.1%） | 用现在的代码整本重跑（27/27）：252 个可比数字里 55 个差 5% 以上，8 张图像素差 ≤1.2%；前 6 步差 0.6% 以内，之后梯度范数在两侧都逐步跳动 |
| [Autograd3InverseDesign](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd3InverseDesign/) · [逐项数据](comparisons/Autograd3InverseDesign.md) | 1.513e+10 | 轨迹差异 | 最终设计的功率转换率：97.10% / 97.12%（0.0%）<br>第 1 步的目标值：−0.03995 / −0.03995（0.0%），梯度范数：0.0004596 / 0.0004602（0.1%） | 用现在的代码整本重跑（28/28）：118 个可比数字里 16 个差 5% 以上，26 张图像素差 ≤8.6%；中途的走法不同；参考第 6～20 步的结构放到 OpenEM 里算，目标值最多差 1.2% |
| [Autograd26DiffractiveBeamSplitter](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd26DiffractiveBeamSplitter/) · [逐项数据](comparisons/Autograd26DiffractiveBeamSplitter.md) | 1.839e+10 | 轨迹差异 | 第 1 步的目标值：0.8790 / 0.8789（0.0%），梯度范数：1.249e-3 / 1.188e-3（4.9%）；参考的最终设计，效率：0.89 / 0.89 | 现在的代码跑了第 1 步和参考的最终设计，整个搜索要二十几个小时，没有重跑；逐项数据是 2026 年 9 月整本跑的那次 |
| [Autograd31GratingCouplerWithBeamOptimization](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd31GratingCouplerWithBeamOptimization/) · [逐项数据](comparisons/Autograd31GratingCouplerWithBeamOptimization.md) | 2.455e+10 | 轨迹差异 | 优化后的耦合效率，单层：0.3530 / 0.3565（1.0%），加反射层：0.6853 / 0.6781（1.1%） | 用现在的代码整本重跑（15/15）：177 个可比数字里 25 个差 5% 以上，7 张图像素差 ≤4.6%；差 5% 以上的都是中途的梯度范数 |
| [Autograd17BandPassFilter](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd17BandPassFilter/) · [逐项数据](comparisons/Autograd17BandPassFilter.md) | 3.393e+10 | 轨迹差异 | 优化结束时的目标值：0.710 / 0.659（7.2%）<br>第 1 步的目标值：−1.078 / −1.077（0.0%），梯度范数：0.0272 / 0.0266（2.0%） | 用现在的代码整本重跑（38/38）：149 个可比数字里 56 个差 5% 以上，43 张图像素差 ≤21.1%；参考的最终结构放到 OpenEM 里算，通带里的透射最高 0.957，参考值 0.952，通带的边缘相同 |
| [Autograd1Intro](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd1Intro/) · [逐项数据](comparisons/Autograd1Intro.md) | 5.001e+10 | 基本一致 | 功率：0.552 / 0.546（1.0%）<br>功率对介电常数的导数：−0.1614 / −0.1517（6.0%） | 用现在的代码整本重跑（17/17）：7 个可比数字里 1 个差 5% 以上，4 张图逐像素相同；网格加密到 0.36 倍，OpenEM 的导数是 −0.1489，伴随法和有限差分给出的一样，所以 OpenEM 在这套网格上更接近收敛值 |
| [Autograd8WaveguideBend](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd8WaveguideBend/) · [逐项数据](comparisons/Autograd8WaveguideBend.md) | 5.294e+10 | 一致 | 优化结束时的透射：0.9683 / 0.9686（0.0%）<br>初始目标值：0.5688 / 0.5689（0.0%），梯度范数：0.5415 / 0.5418（0.1%） | 用现在的代码整本重跑（34/34）：184 个可比数字最大差 2.8%，8 张图像素差 ≤0.9%；40 步逐步一致 |
| [Autograd0Quickstart](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd0Quickstart/) · [逐项数据](comparisons/Autograd0Quickstart.md) | 7.186e+10 | 一致 | 优化结束时的场强：2432 / 2429（0.1%）<br>方块边长：4.08 / 4.09 µm（0.2%） | 用现在的代码整本重跑（5/5）：21 个可比数字最大差 1.5%，1 张图像素差 ≤0.5%；逐步一致 |
| [Autograd21GaPLightExtractor](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd21GaPLightExtractor/) · [逐项数据](comparisons/Autograd21GaPLightExtractor.md) | 7.396e+10 | 轨迹差异 | 优化结束时 Ez 偶极子的通量：896 / 861（4.0%），Ey：873 / 860（1.6%）<br>第 1 步的目标值：9.46 / 9.39（0.8%） | 用现在的代码整本重跑（24/24）：210 个可比数字里 24 个差 5% 以上，73 张图像素差 ≤15.0%；前 10 步差 2.7% 以内，第 11 步起走法不同 |
| [Autograd29SourceGradients](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd29SourceGradients/) · [逐项数据](comparisons/Autograd29SourceGradients.md) | 7.911e+10 | 轨迹差异 | 参考的最终设计，归一化聚焦功率：5.796 / 5.814（0.3%）<br>初始聚焦功率：0.0263 / 0.0245（6.8%），梯度范数：0.331 / 0.307（7.3%） | 聚焦功率的绝对值随网格变：每个波长取 10、14、20、28 格时，初始设计在 OpenEM 里是 0.0246、0.0261、0.0273、0.0285。现在的代码只跑了搜索的前 5 步，逐项数据是 2026 年 9 月整本跑的那次 |
| [Autograd24DigitalSplitter](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd24DigitalSplitter/) · [逐项数据](comparisons/Autograd24DigitalSplitter.md) | 9.556e+10 | 轨迹差异 | 第 1 步的目标值：0.1113 / 0.1031（7.4%）；把参考的三个设计放到 OpenEM 里算：0.313、0.409、0.443 / 0.306～0.309、0.406、0.441 | 第 1 步的差别来自网格：加密以后 OpenEM 是 0.107。现在的代码只跑了搜索的前几步，逐项数据是 2026 年 9 月整本跑的那次 |
| [Autograd9WDM](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd9WDM/) · [逐项数据](comparisons/Autograd9WDM.md) | 9.868e+10 | 轨迹差异 | 第 1 步的目标值：−2.3286 / −2.3284（0.0%），梯度范数：0.03447 / 0.03452（0.1%）<br>优化结束时的目标值：−0.713 / −0.957 | 用现在的代码整本重跑（32/32）：221 个可比数字里 69 个差 5% 以上，58 张图像素差 ≤17.4%；前 8 步差 1% 以内，之后走法不同，OpenEM 这次搜到的结构差一些 |
| [Autograd10YBranchLevelSet](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd10YBranchLevelSet/) · [逐项数据](comparisons/Autograd10YBranchLevelSet.md) | 1.297e+11 | 轨迹差异 | 优化结束时的效率：0.489 / 0.487（0.4%）<br>第 1 步的目标值：0.3557 / 0.3560（0.1%），梯度范数：0.0399 / 0.0398（0.4%） | 用现在的代码整本重跑（30/30）：702 个可比数字里 171 个差 5% 以上，10 张图像素差 ≤5.3%；中途的目标值和梯度走法不同 |
| [Autograd27Smatrix](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd27Smatrix/) · [逐项数据](comparisons/Autograd27Smatrix.md) | 1.553e+11 | 轨迹差异 | 器件的透射功率：0.9711 / 0.9714（0.0%）<br>初始目标值：0.2660 / 0.2664（0.2%），梯度范数：0.0286 / 0.0286 | 用现在的代码整本重跑（26/26）：108 个可比数字里 13 个差 5% 以上，33 张图像素差 ≤1.7%；优化中途目标值最多差 19% |
| [Autograd2GradientChecking](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd2GradientChecking/) · [逐项数据](comparisons/Autograd2GradientChecking.md) | 1.718e+11 | 一致 | 透射：0.7852 / 0.7851（0.0%），传输矩阵的精确值 0.7858<br>透射对介电常数的导数：−0.2817 / −0.2816（0.0%），精确值 −0.2766 | 用现在的代码整本重跑（18/18）：32 个可比数字最大差 0.0%，1 张图逐像素相同 |
| [Autograd12LightExtractor](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd12LightExtractor/) · [逐项数据](comparisons/Autograd12LightExtractor.md) | 3.106e+11 | 轨迹差异 | 最终设计的耦合效率，频带里最大：0.966 / 0.985（2.0%），最小：0.820 / 0.967 | 用现在的代码整本重跑（30/30）：3 个可比数字里 1 个差 5% 以上，11 张图像素差 ≤20.2%；两侧搜到的结构不同；把参考的最终结构放到 OpenEM 里算，珀塞尔因子是 48.1，参考值 47 |
| [Autograd18TopologyBend](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd18TopologyBend/) · [逐项数据](comparisons/Autograd18TopologyBend.md) | 9.530e+11 | 轨迹差异 | 优化结束时的目标值：0.7559 / 0.7561（0.0%）<br>第 1 步的目标值：−0.9875 / −0.9874（0.0%），梯度范数：0.01181 / 0.01184（0.2%） | 用现在的代码整本重跑（21/21）：100 个可比数字里 21 个差 5% 以上，32 张图像素差 ≤1.1%；中途的走法不同，最后到了同一个水平 |
| [Autograd13Metasurface](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd13Metasurface/) · [逐项数据](comparisons/Autograd13Metasurface.md) | 1.291e+12 | 一致 | 优化结束时的损失：0.1185 / 0.1190（0.4%）<br>初始损失：0.246 / 0.246 | 用现在的代码整本重跑（25/25）：8 个可比数字最大差 2.8%，7 张图像素差 ≤10.1%；参考只打印了最后一步；最终图案有 10% 的像素不同 |
| [Autograd6GratingCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd6GratingCoupler/) · [逐项数据](comparisons/Autograd6GratingCoupler.md) | 1.304e+12 | 轨迹差异 | 优化后的耦合损耗：−1.78 / −1.85 dB（3.9%）<br>优化结束时的目标值：0.6367 / 0.6229（2.2%） | 用现在的代码整本重跑（22/22）：377 个可比数字里 87 个差 5% 以上，4 张图像素差 ≤11.8%；起点是随机的，notebook 没有固定随机种子，所以中途不能逐步比 |
| [Autograd0QuickstartII](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd0QuickstartII/) · [逐项数据](comparisons/Autograd0QuickstartII.md) | 1.393e+12 | 一致 | 优化后的透射：43.8% / 43.8% | 用现在的代码整本重跑（6/6）：14 个可比数字全部相同，1 张图像素差 ≤0.1%；逐步一致 |
| [Autograd16BilayerCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd16BilayerCoupler/) · [逐项数据](comparisons/Autograd16BilayerCoupler.md) | 1.543e+12 | 轨迹差异 | 优化结束时的目标值：0.9531 / 0.9449（0.9%）<br>第 1 步的目标值：−0.8573 / −0.8573，梯度范数：0.002765 / 0.002702（2.3%） | 用现在的代码整本重跑（26/26）：96 个可比数字里 24 个差 5% 以上，37 张图像素差 ≤13.0%；参考的最终结构放到 OpenEM 里算，效率是 50.20%，参考值 50.47% |
| [Autograd15Antenna](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd15Antenna/) · [逐项数据](comparisons/Autograd15Antenna.md) | 1.563e+12 | 轨迹差异 | 优化结束时的增强倍数：701 / 940<br>第 1 步的目标值：0.002172 / 0.002175（0.1%） | 用现在的代码整本重跑（31/31）：128 个可比数字里 37 个差 5% 以上，28 张图像素差 ≤6.5%；前 11 步的增强倍数差 4% 以内，之后走法不同。把参考第 4～11 步的结构放到 OpenEM 里算，增强倍数相差不超过 11% |
| [Autograd22PhotonicCrystal](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd22PhotonicCrystal/) · [逐项数据](comparisons/Autograd22PhotonicCrystal.md) | 2.907e+12 | 轨迹差异 | 优化结束时的目标值：0.9457 / 0.9466（0.1%）<br>第 1 步的目标值：0.5039 / 0.4940（2.0%），梯度范数：4.592 / 4.675（1.8%） | 用现在的代码整本重跑（27/27）：31 个可比数字里 7 个差 5% 以上，8 张图像素差 ≤3.7%；10 步的目标值都差 3% 以内，差 5% 以上的全是后几步的梯度范数 |
| [Autograd7Metalens](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd7Metalens/) · [逐项数据](comparisons/Autograd7Metalens.md) | 3.140e+12 | 一致 | 没有优化时焦点的光强：0.00414 / 0.00419（1.1%），归一化以后是 0.2325 / 0.2365（1.7%）<br>10 步优化以后：23.3 / 22.4（3.9%） | 用现在的代码整本重跑（25/25）：230 个可比数字里 56 个差 5% 以上，6 张图像素差 ≤2.9%；第一步的梯度，195 个分量的方向几乎相同（夹角的余弦 0.9995），长度差 1.1%；差 5% 以上的数是其中很小的分量，还有优化途中几步的梯度大小 |
| [Autograd25WaveguideCrossing](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd25WaveguideCrossing/) · [逐项数据](comparisons/Autograd25WaveguideCrossing.md) | 3.507e+12 | 轨迹差异 | 优化结束时的目标值：0.9495 / 0.9490（0.0%）<br>初始的中心波长透射：0.7748 / 0.7772（0.3%），第 1 步梯度范数：0.00234 / 0.00256（9.6%） | 用现在的代码整本重跑（21/21）：79 个可比数字里 25 个差 5% 以上，33 张图像素差 ≤11.3%；25 步的目标值都差 3.2% 以内，差 5% 以上的全是梯度范数；参考的最终结构放到 OpenEM 里算，目标值差 0.05% |

## 未列入的 12 本

这些例子没有放进表里，每一本都写明差多少、原因是什么。

其中 3 本原来在表里，记的是「基本一致」，这一版移到这里：ParameterScan、ParameterScanWebRun 和 DirectionalCoupler。
在例子自己的网格上，它们有的端口功率差到 0.06～0.20，不能再算基本一致。另外 9 本，有的在一张显卡上跑不完，
有的参考值或者结论量本身有问题，有的差别还没有查清。上一版撤下的 PlasmonicNanoparticle 和 WaveguideCrossing
已经改好，重新算过以后都对得上，放回了表里。

前四本是同一类结构：两根斜侧壁的波导靠得很近，光从一根换到另一根。在例子自己的网格上，OpenEM 用默认的平均办法
算出来有偏差，偏差多少逐本写在下面。原因是侧壁底下那几格里有三种材料，默认的办法在那里算得不够准，光换过去的快慢
就差了百分之几，走完整段以后功率差得更多。OpenEM 还有一种平均办法，设 `OPENEM_AVERAGING=tensor` 打开；网格加密以后，
两种办法都靠向同一个值，下面叫「收敛值」，是逐步加密再外推得到的。打开这个选项，不加密网格也能减掉大半偏差。
它没有设成默认，因为单根波导和圆环用默认的办法更准。表里只放默认设置下的结果，所以这四本留在这里：

- [ParameterScan](https://www.flexcompute.com/tidy3d/examples/notebooks/ParameterScan/)：光完全换到另一根波导需要的耦合长度，参考值是 9.14 µm，OpenEM 是 8.43 µm；每个波长从 16 格加到 24、32 格，依次是 8.71、8.85 µm；
  收敛值是 9.13～9.18 µm；打开选项，原网格上是 9.02 µm。耦合长度为 5 和 12 µm 时，交叉口分到的功率，
  参考值是 0.384 和 0.657，OpenEM 是 0.491 和 0.453，九个长度上最多差 0.20；
- [ParameterScanWebRun](https://www.flexcompute.com/tidy3d/examples/notebooks/ParameterScanWebRun/)：上面那根波导里的功率，参考值是 0.048，OpenEM 是 0.108；网格细到 1.5 倍和 2 倍时是 0.077 和 0.071；收敛值是 0.053～0.059；
  打开选项，原网格上是 0.062；
- [DirectionalCoupler](https://www.flexcompute.com/tidy3d/examples/notebooks/DirectionalCoupler/)：三个波长上，上面那根波导里的功率，参考值是 0.674、0.526、0.133，OpenEM 是 0.592、0.595、0.161；网格细到 2 倍和 3 倍时是
  0.636、0.549、0.142 和 0.650、0.532、0.136；收敛值是 0.66、0.52、0.13；打开选项，原网格上是 0.632、0.544、0.139；
- [DirectionalCouplerSurrogate](https://www.flexcompute.com/tidy3d/examples/notebooks/DirectionalCouplerSurrogate/)：100 个随机设计逐个对过，输出功率最多差 0.028。其中一个设计，上面那根波导里的功率，参考值是 0.170，OpenEM 是 0.144；
  网格细到 1.5 倍和 2 倍时是 0.178 和 0.187；收敛值是 0.20～0.21；打开选项，原网格上是 0.195。
  后面训练神经网络的部分不是电磁仿真，没有跑；
- [AdvancedGaussianSources](https://www.flexcompute.com/tidy3d/examples/notebooks/AdvancedGaussianSources/)：前 28 个单元两侧一致。第 29 个单元的仿真有 4.9 亿格，要 85 GB 以上的显存，一张显卡放不下；没有为了跑完而改粗网格；
- [MetasurfaceHologram](https://www.flexcompute.com/tidy3d/examples/notebooks/MetasurfaceHologram/)：前 15 个单元打印的四个结论数字都相同。最后的整块全息图有 10.9 亿格，一张显卡放不下；没有为了跑完而改粗网格；
- [AndersonLocalization](https://www.flexcompute.com/tidy3d/examples/notebooks/AndersonLocalization/)：三块板，里面随机放着小球。第一块是绝缘小球，透射谱和衰减都对得上。第二块是 3.4 万个金属小球，透射大小和衰减对得上，
  但谱上每个尖峰的位置不同：这些峰来自只有一两格宽的缝隙，金属边界在网格上处理得稍有不同，峰就会移动。
  第三块是 36.7 万个金属小球。光在里面散不开，两边都集中在光源正后方：离中心 2 µm 以内的光强和 5 µm 以外的相比，
  0.8 ps 时 OpenEM 是 15 倍，参考结果是 10 倍；1.5 ps 时是 9 倍和 15 倍。但是透过去的功率，OpenEM 只有参考结果的六分之一。
  这个数在 notebook 用的网格上还没有稳定：只看前 0.6 ps 透过的能量，OpenEM 是参考结果的 13%，网格加密到 1.5 倍后是 27%。
  再加密的仿真没有做，所以不知道两边谁更接近收敛值。以前 OpenEM 让这个 0.25 µm 见方的光源从整个截面发光，这个错误已经改正；
- [MetalOxideSunscreen](https://www.flexcompute.com/tidy3d/examples/notebooks/MetalOxideSunscreen/)：参考值的透射在 0.35～0.8 µm 低了 0.06～0.08，相当于参考结果里有 6%～8% 的功率被吸收。按小球的吸收公式，
  这些氧化物小球在那里只吸收约 0.04%，OpenEM 是 0.1%～0.2%。
  这里比的是浓度 10% 的那个仿真；浓度 20% 的没有跑完，没有比较；
- [RadiativeCoolingGlass](https://www.flexcompute.com/tidy3d/examples/notebooks/RadiativeCoolingGlass/)：透射的峰值是 0.384，参考值是 0.319；波长 18 µm 处的反射是 0.085，参考值是 0.011。差别来自网格：小球的直径只有 2.5 格。
  网格加密到 2 倍和 4 倍，OpenEM 的透射峰值是 0.392 和 0.387，一直在参考值上方；反射在加密以后还在变
  （单独一层小球，12.5 µm 处从 0.055 升到 0.107），两边都没有算准；
- [WebAPI](https://www.flexcompute.com/tidy3d/examples/notebooks/WebAPI/)：场的幅值（中位数）是参考值的 0.90（Ex）和 0.84（Ey）。差别在光源：这是一片 0.4 µm 见方的均匀电流，边缘正好压在网格线上。
  边缘上的点 OpenEM 按半格算，参考结果相当于按一整格算，也就是一片 0.45 µm 见方的电流：OpenEM 照这样算，和参考值相差不到 3%。
  网格加密到 4 倍再比，OpenEM 在原网格上差 6% 和 8%，参考结果差 21% 和 23%；
- [CMOSRGBSensor](https://www.flexcompute.com/tidy3d/examples/notebooks/CMOSRGBSensor/)：到达硅的光，绿色和参考值相同（0.207 对 0.205），蓝色是参考值的 1.40 倍（0.087 对 0.062），红色是 1.57 倍（0.091 对 0.058）。
  三种滤光材料各取 1 µm 厚的薄膜单独算，OpenEM 和传输矩阵法的精确值相差不到 0.1%。
  参考结果的场里，蓝光和红光在滤光片上下两个表面处（前后 0.1 µm 以内）各少了 16%～23%，而这两种材料在 0.1 µm 里最多吸收 3%；
  在滤光片内部，以及绿光，两边相同；
- [Autograd4MultiObjective](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd4MultiObjective/)：单元的高度正好是 5 个波长，有几个衍射级次贴着吸收层走，这两个结论量本身就不确定：平均功率的参考值是 2.64，OpenEM 是 3.02；
  它的导数，参考值是 −0.847，OpenEM 是 −0.041，吸收层从 8 层加到 96 层时 OpenEM 自己就从 +0.18 变到 −0.24。同一个设计下，
  OpenEM 的伴随导数和直接差分相差 0.08 以内。

## 怎么复现

对照用的 notebook 是 Flexcompute 的 Tidy3D example library，版权归其所有，本仓库**不重新分发**——
表里每个例子的链接指向官方页面。要复现某一本：从官方取 notebook，装上 OpenEM 的钩子
（`openem.install()`，见 [tutorial.md](tutorial.md)），整本重跑，再与官方页面上的输出对照。

判定按本页开头那张表：可比数字与结论量的最大相对差 ≤5% 记「一致」，5%～20% 记「基本一致」，
差异集中在近零量或本身不收敛的指标上也归后者。图先按像素差筛，再并排看有没有真差异。
第一轮这样看漏过几处，所以 2027 年 1 月把每一本都重新核对了一遍，表里写的是这一次的结论。除了备注里写明的几本，
都用现在的代码从头到尾重跑过。
