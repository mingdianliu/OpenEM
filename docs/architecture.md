# 代码结构

一句话：`scene/` 把一个 `Simulation`（OpenEM 自己的 `openem.em`，或者 Tidy3D 的）翻译成一份纯 numpy 的
场景数据，`solver.py` 带着 `kernels/*.cu` 把它在 GPU 上推完，`nb/` 组装出 `SimulationData`，并接住为 Tidy3D
写的脚本和 notebook 的调用。

一次求解的数据流：

```
em.Simulation 或 td.Simulation
   │  scene.from_simulation()          网格、光栅化、材料：em 对象由 OpenEM 自己算；td 对象取用客户端算好的
   │                                   （没装附加包时材料由 OpenEM 自己平均）。单位 µm → 米
   ▼
 Scene（纯 numpy 的数据模型，model.py）
   │                                   在内存里直接交给求解器；只有 OPENEM_SUBPROCESS=1 时先存成 scene.npz
   ▼
 solver.run()                          建表 → 显存分配上传 → 主循环 → 监视器读出
   │                                   （device.py 是唯一发射内核的地方）
   ▼
 原始相量 / 时域序列
   │  normalize + td_readout           零拟合换算到 Tidy3D 的口径
   ▼
 SimulationData                        nb/backend.py 组装；输入是哪个库的对象，结果就用哪个库的
```

## 目录树

```
openem/
├── __init__.py            包入口：install() 装钩子，run() 直接解一个 Simulation；模块边界写在它的 docstring 里
│
├── em/                    OpenEM 自己的仿真对象和结果对象，类名、字段和单位与 Tidy3D 的一样
├── scene/                 Simulation → Scene，也是单位换算的地方
│   ├── kinds.py           按类名认对象，所以两种库的对象走同一套代码，不用 import tidy3d
│   ├── waves.py           平面波源的方向、偏振和场
│   ├── beams.py           高斯光束源的场
│   ├── guided.py          仿真里一个截面上的导波模式：取出截面交给 waveguide.py，换算单位并按功率归一化
│   ├── build.py           把 media / boundaries / sources / monitors 拼成一个 Scene
│   ├── media.py           ε 与电导率，以及材料类型的 fail closed
│   ├── poles.py           材料 → 极点表（只和材料有关，不涉及网格）
│   ├── weights.py         每格里各种材料的几何权重：自己平均时直接用体积分数，否则从 ε 的取值反解（不涉及极点）
│   ├── dispersion.py      极点表 + 几何权重 → 求解器要的 CSR 表
│   ├── boundaries.py      边界类型、CPML 系数、Absorber 电导率、边界拓扑的 fail closed
│   ├── sources.py         平面波单向注入、点偶极子、对称面的镜像源
│   ├── modes.py           模式源与 ModeMonitor：把平面上的场投影到导波模式
│   ├── mode_ahead.py      显卡计算的同时另开几个进程，先把 ModeMonitor 要用的导波模式解出来
│   ├── monitors.py        通量 / 频域场 / 时域场三类监视器
│   ├── derived.py         由别的监视器算出来的监视器：和光束的重叠、散点上的场、偶极子辐射，先拆成场监视器
│   ├── mode_time.py       ModeTimeMonitor：每一步的模式振幅
│   ├── oneway.py          ABCBoundary、ModeABCBoundary、InternalAbsorber：只让一种波或一个模式出去的面，以及源外面的导体框
│   ├── projection.py      远场投影监视器拆成六个面的近场监视器；变换本身，td.Simulation 交给客户端，openem.em 的用 farfield.py
│   ├── graded.py          极点随位置变化的色散介质（CustomPoleResidue 这一类）：每格一组自己的极点
│   ├── nonlinear.py       非线性介质（nonlinear_spec）：二阶和三阶极化率、Kerr、双光子吸收和它产生的自由载流子
│   ├── magnetic.py        理想磁导体（PMCMedium）：里面的 H 保持为零
│   ├── permeability.py    有磁导率的介质：界面上的平均、极点，以及还不认识磁导率的功能在这里报错
│   ├── gyrotropy.py       静磁场里的铁氧体：每个格子里占多少、磁化强度作用在哪些 H 上
│   ├── mirror.py          有对称面时，把只画在上半边的结构补成两边都有
│   ├── images.py          有对称面时，给只放在一边的源补上另一边的镜像
│   ├── balls.py           由上千个球组成的一组结构：用最近的球心判断一个点在不在里面
│   ├── unread.py          求解器不会理会的设置：改变物理的报错，只影响精细程度的打印一次说明
│   ├── modulation.py      时变介质（modulation_spec）的提取与 fail closed
│   ├── subpixel.py        local subpixel 的全局开关，以及 subpixel 平均由谁来算（附加包还是 OpenEM 自己）
│   ├── geometry.py        OpenEM 自己的 subpixel 平均：把仿真里的结构交给 mixing.py，得到每个分量的 ε
│   ├── meshing.py         OpenEM 自己的网格：从结构里收集要求交给 mesh.py，网格线再写回 Simulation
│   ├── refinement.py      网格的额外要求：override_structures、snapping_points、金属层的拐角和窄缝
│   ├── ports.py           集总端口：从 sim.attrs 读出来，落到网格上
│   ├── surface.py         真实金属的表面损耗：金属仍是理想导体，表面电阻（或整个频段上的表面阻抗）加在贴着表面的 H 上
│   ├── rim.py             带厚度的铜箔在金属片边缘多出来的那部分损耗
│   ├── conformal.py       弯曲或倾斜的导体表面：每条棱、每个面有多少在导体外面（默认不用）
│   ├── cut_loss.py        这种表面如果有损耗，被它切到的每个面上损耗多少
│   ├── wavespeed.py       网格上的波比真实的慢一点：在略低的频率上记录场，让波长正好等于真实波长（默认不用）
│   ├── wideband.py        在整个频段上成立的介质损耗：把标了损耗角正切的介质的电导率换成弛豫项
│   ├── normalize_td.py    「原始 DFT → 监视器数据」的源谱除数
│   ├── cache.py           磁盘缓存的公共件：数组哈希、缓存目录、原子写
│   └── _util.py           Yee 坐标、分量键、符号、平面索引这些小工具
│
├── nb/                    运行、组装结果，以及 Tidy3D 脚本和 notebook 的接入
│   ├── backend.py         openem.run 和被接管的 web.run：建场景 → 求解 → 归一化 → 组装 SimulationData
│   ├── derived.py         scene/derived.py 那些监视器的数据：由记录下来的场算出来
│   ├── tasks.py           web.upload / start / monitor / load / download：仿真留在本机，load 时才求解
│   ├── solve_worker.py    解一个场景（内存里的，或者 scene.npz），结果存成 ours.npz，也可当子进程用
│   ├── autograd_hook.py   钩子本体：接管 tidy3d 的正向 / 伴随入口，以及 Job / Batch 壳
│   ├── field_adjoint.py   场和模式监视器的伴随源：把读数的权重原样转置，放到每个采样点上
│   └── shapegrad.py       几何参数和介质参数的伴随梯度，改走 ε 图扰动的离散链式法则
│
├── solver.py              主循环：每步按 update_h → 注入 → update_e → 注入 → 色散 → 吸收 → 采样发射内核
├── device.py              CUDA 侧的唯一入口：内核编译、发射、内核级计时
├── device_tables.py       显存分配与上传：host 侧建好的表 pad 到 pitch、搬上设备
│
├── sources_setup.py       建表：平面波 / TFSF 盒 / 模式源 / 偶极子 / 时变介质
├── monitors_setup.py      建表：四类监视器的缓冲、DFT 相位表、发射几何、共享快照与批量采样
├── dispersion_setup.py    建表：色散条目重排（去重 / 分桶 / 推迟 / 内域分治）与吸收体表
├── setup_tables.py        上面三个加 pitch.py 的再导出 shim，老调用点继续可用
│
├── model.py               求解器的数据模型（Scene 及其各部分），不 import tidy3d
├── grid.py                非均匀 Yee 网格
├── coeffs.py              E/H 更新系数、PML 轴表、PEC 掩膜、cacb 查表、psi 开关
├── cpml.py                CPML 剖面与递推系数
├── fusion.py              各条融合与快路径的门槛和发射参数
├── pitch.py               数组 pitch / pad / 上传工具（z 维 pitch 的唯一出处）
├── readout.py             监视器的步内采样、批清算与读出
├── plane_time.py          场以外的时域采样：面上的功率、模式振幅、自由载流子密度
├── flux.py                相量 → 坡印廷矢量 → 平面通量
├── colocate.py            Yee 原位 → 监视器坐标的共位
├── fold.py                对称性折叠：按 symmetry 折成半域 / 四分之一域 / 八分之一域（目前只用于测速，
│                          openem.run 推进整个区域）
├── normalize.py           换算到 Tidy3D 的归一化口径，零拟合
├── td_readout.py          场相量转成 Tidy3D 的输出口径（不 import tidy3d，也不 import cupy）
├── shutoff.py             早停判据，三个量任一达标即停
├── apodization.py         切趾：频域监视器 DFT 累加的时间窗
├── tfsf1d.py              TFSF 盒的 1D 辅助网格
├── tfsf_oblique.py        TFSF 盒壳上每一格要的入射场在表里的位置；斜入射时辅助线沿 k̂，按投影位置插值
├── tfsf_column.py         斜入射或放在分层介质里的 TFSF 盒：入射波由沿注入轴的一列格子算出来
├── oneway.py              单向吸收面上的 E 怎么更新：系数表和 numpy 实现
├── tilted.py              在整个频段里保持同一个角度的平面波：换到沿表面推迟的时间里算（只见 numpy）
├── tilted_gpu.py          上一条在 GPU 上的推进
├── oblique.py             周期单元里斜入射的平面波：每个频率的角度、一次运行能覆盖的频段、源随频率的修正（只见 numpy）
├── waveform.py            源的时间波形与频谱：调用仿真里脉冲对象自己的函数，逐步采样成表
├── serialize.py           Scene 的 npz 存取
├── results.py             求解结果的数据类
├── knobs.py               61 个 OPENEM_* 环境变量的总表：默认值、类别、用途
├── units.py               长度单位
│
├── rf.py                  集总端口的用户接口：LumpedPort、solve、S 参数 / 输入阻抗 / Touchstone
├── ports.py               集总端口的数值部分：端口格上的电阻和电流源，电压、电流、S 参数（只见 numpy）
├── mesh.py                渐变直角网格生成：界面上的固定线、每段的最大步长、相邻格的尺寸比（只见 numpy）
├── raster.py              各种形状在一个平均体积里占多少体积（只见 numpy）
├── mixing.py              subpixel 平均：按体积分数和界面法向混合出每格的 ε（只见 numpy）
├── facets.py              由三角形面围成的物体在一个平均体积里占多少体积、界面朝哪边
├── waveguide.py           波导模式：在 Yee 网格的一个截面上解特征值问题，直波导、弯曲波导、斜穿过截面的波导（只用 numpy 和 scipy）
├── waveports.py           波端口：导波模式怎么送进结构，S 参数怎么从模式振幅得到
├── cutoff.py              波导截止频率上的振荡：记录结束以后还剩多少，从记录的后一段拟合出来（只用 numpy 和 scipy）
├── network.py             电路网络：传输线、电阻、电感、电容和已知 S 参数的部件连成的电路；能读 Touchstone 文件
├── resonance.py           从衰减的时域信号里找谐振频率和 Q
├── transient.py           由端口的 S 参数算出阶跃或脉冲经过结构后的样子
├── sar.py                 有损耗的物体每单位体积吸收的功率，以及比吸收率（SAR）在 1 g、10 g 上的平均
├── gradient.py            em.Simulation 的梯度：再跑一次，电流放在监视器读过的每个采样点上，两份场相乘
├── pullback.py            目标函数对监视器数据的导数 → 对网格上每个采样点的导数（各种读数的转置）
├── spec.py                用纯数据写的仿真描述：检查、补默认值、建成 Simulation（用 OpenEM 自己的网格）
├── wideband.py            在一个频段上拟合弛豫项：虚部不随频率变的介电常数、(jω)^(-1/2)（只见 numpy）
├── farfield.py            远场：包住结构的长方体表面上的场 → 方向图、散射截面、方向性系数、辐射功率（只见 numpy）
├── cpu_solver.py          只用 numpy 的时间推进，没有 GPU 的机器用（OPENEM_ENGINE=cpu）
├── antennas.py            微带线和贴片天线的教科书设计公式，以及由它们生成的完整仿真描述
├── cli.py                 命令行入口：openem serve
│
├── ui/                    本地网页界面（openem serve）
│   ├── server.py          网站页面加一套 JSON 接口；同一时刻只让一个求解占用 GPU
│   ├── templates.py       搭建器的场景模板（和网站共用 templates.json）
│   ├── store.py           项目、每次运行和对话记录在硬盘上怎么放：一个项目一个文件夹
│   ├── studio.py          对话界面拿一份仿真描述做的三件事：画出模型和网格、在 GPU 上求解、把结果读回来
│   ├── assistant.py       两个对话框背后的语言模型：chat-completions 接口，只能调用十一个工具
│   ├── codex.py           改用 Codex 命令行工具回答（用它自己的登录），它自带的能力全部关掉
│   ├── command.py         改用任意一个命令行程序回答
│   ├── importing.py       页面上传来的其他软件的工程：在单独的进程里转成仿真描述
│   ├── apart.py           在单独的进程里做一件事，限制时间和内存：转换工程、估计有限元的规模
│   └── api.py             对话页面的请求：项目、描述、导入、对话、运行
├── autograd_hook.py       转发 shim → nb/autograd_hook.py
├── shapegrad.py           转发 shim → nb/shapegrad.py
│
├── migrate/               把其他软件的工程转成仿真描述，并报告每个特征怎么处理；工程文件只当数据读，不执行
│   ├── files.py           一起给出的几个文件各是什么：工程本身、整个几何、某个特征的几何
│   ├── comsol.py          COMSOL 模型 → 描述：材料、壁面、端口、频率、监视器
│   ├── comsol_geometry.py、comsol_selections.py   按步骤画出几何，再按编号或名字找到面和体
│   ├── java.py、tree.py、expressions.py           读 Java 文件里的调用、留下的特征树和表达式
│   ├── mph.py             从 COMSOL 保存的模型（.mph）里读出同样的特征树，还有建好的几何
│   ├── saved.py           .mph 里存的几何是不是按现在的参数建的，不是就怎么重新画、怎么核对
│   ├── hfss.py            HFSS 设计 → 描述：几何体、材料、边界条件、端口、频率
│   ├── hfss_design.py     HFSS 设计的记录，下面两种读法都填它
│   ├── script.py、pyaedt.py   按语法树读 PyAEDT 脚本，只认识列出来的操作，不执行
│   ├── layout.py          脚本用 PyEDB 一层一层画的电路板
│   ├── aedt.py            读 HFSS 保存的工程文件（.aedt、.aedtz）
│   ├── solids.py          用 Gmsh 做实体的布尔运算，读 STEP 文件；用到时才加载
│   ├── mesh_file.py       从 COMSOL 导出的网格（.mphtxt）还原几何，不需要 Gmsh
│   ├── geometry_file.py   读 COMSOL 自己格式的几何文件（.mphbin、.mphtxt）：曲线、曲面和它们怎么相连
│   ├── boundaries.py      几何文件里的面 → 实体，按文件算出的面积和体积核对
│   ├── bodies.py          实体 → 描述里的长方体、圆柱、球、多边形或三角网格
│   └── report.py          每个特征的处理结果
│
├── fem/                   有限元求解器，在频域里解同一个仿真；网格用 Gmsh，方程组用 cuDSS 或 scipy，都是用到时才加载
│   ├── solve.py           入口：run() 和 modes()，把端口、平面波和监视器接到方程上，结果和 FDTD 的是同一种对象
│   ├── mesh.py            用 Gmsh 画出结构、切开、决定单元大小，生成四面体网格
│   ├── problem.py         方程：介质、导体、表面阻抗、吸收层、端口的源、谐振
│   ├── guide.py           波端口：截面三角形上的导波模式，以及它们构成的端口
│   ├── space.py           未知数的编号：边、面、单元内部，以及低频时用的节点电位
│   ├── element.py         单元上的边元和节点函数、积分点、弯曲单元的坐标映射
│   ├── assembly.py        单元矩阵和表面积分（numpy）
│   ├── gpu.py             同样的矩阵用 kernels/fem.cu 在显卡上算
│   ├── linear.py          稀疏矩阵、残差修正、scipy 的分解
│   ├── cudss.py           cuDSS 的接口
│   └── fields.py          从解里取出任意点上的场
└── kernels/               25 个 .cu 文件，一共 85 个内核，全是 extern "C" __global__
    ├── yee.cu             通用非均匀 Yee 更新 + 三轴 CPML（每轴独立地是周期或吸收，介质可有损）
    ├── yee_lean.cu        内域瘦内核 + 边界壳分治（默认关，实测更慢）
    ├── yee_habs.cu        update_h 与 H 族吸收衰减融成一个内核
    ├── yee_fused.cu       H 与 E 一趟做完（默认关，实测更慢）
    ├── yee_edge.cu        上一条的收尾内核
    ├── yee_ade.cu         极点更新内联进 update_e（默认关，实测更慢）
    ├── dispersion.cu      色散材料的辅助微分方程：每个复极点一个一阶方程，梯形法离散
    ├── dispersion_mix.cu  混合平均格：斜界面上算术平均与调和平均的加权和
    ├── tensor.cu          全张量 ε/σ 格的 E 更新，走「D 形式 + 逆张量」
    ├── source_dft.cu      单向平面波注入、伴随的批量点偶极子注入，以及频域监视器的运行时 DFT
    ├── tfsf.cu            TFSF 盒的六面入射修正，通用面内核
    ├── bloch.cu           Bloch（k≠0）场景的复数场内核变体
    ├── absorber.cu        绝热吸收体：按层渐变的匹配有损介质
    ├── absorb_batch.cu    吸收层衰减批量版，一次发射覆盖所有 slab
    ├── modulation.cu      时变介质：每步把被调制格子的 ca/cb 换成当步的值
    ├── nonlinear.cu       非线性介质的格子：线性更新之后解一个二次或三次方程
    ├── oneway.cu          单向吸收面上的 E
    ├── tilted.cu          固定角度的平面波多出来的那一步：从换过的未知量解出 E 和 H
    ├── surface.cu         真实金属的表面损耗：单个频率的表面电阻，以及整个频段上的表面阻抗（表面旁的 H、铜箔边缘上的 E）
    ├── conformal.cu       弯曲的导体表面：被表面切到的面，H 的增量按留在外面的面积补足
    ├── permeability.cu    有磁导率的介质：H 步加进来的增量除以磁导率，磁导率可以有损耗、随频率变
    ├── gyrotropy.cu       静磁场里的铁氧体：每个格子的磁化强度绕静磁场进动，再从 B 里减掉它得到 H
    ├── dft_sub.cu         远场投影的面监视器只累加切向分量
    └── tmon_batch.cu      时域监视器批量采样，一次发射处理全部监视器
```

其余目录：`tests/`（单元测试与哨兵）、`tools/`（金标准、发布体检、两个文档生成器）、
`examples/`（可直接跑的小例子）、`docs/`，以及三个各带一份 README 的目录：

- `validation/`：微带线、耦合线、共面线、带状线、滤波器、耦合器、过孔、天线、金属壁面和整个频段上的损耗共 179 个算例，和闭式公式、
  发表的实测数据、功率守恒对照；其中 33 个还用 openEMS 在同一套网格线上算了一遍。另有 42 次周期单元的运行
  （`periodic.py`：斜入射的平面波、相控阵单元、衍射级次）和 64 次别的程序公开的例子（`published.py`）。
- `evaluation/`：对话助手的评测。脚本扮演用户提需求、回答追问、点运行、问结果，助手给出的每个数字都由
  程序和运行的数据核对。另有一组对照不走对话界面，由模型直接写 Python 脚本（`evaluation/script.py`）。
- `benchmarks/`：五个标准问题上的吞吐量测试，以及 FDTDX、gprMax、Meep、openEMS 在同样问题上的测法。

## 两条 import 边界

这两条不是风格偏好，是测试锁着的硬约束，改动时不要绕过：

- **除了 `nb/autograd_hook.py` 和 `nb/shapegrad.py`，没有模块在顶层 import tidy3d**
  （`tests/test_no_tidy3d_leak.py` 锁住求解链路，以及从仿真描述到结果的整条链路）。
  其余都是函数内的延迟 import，只有输入是 Tidy3D 的对象时才会走到。`scene/` 按类名认对象
  （`scene/kinds.py`），不用 `isinstance(x, td.X)`。所以没装 tidy3d 的机器上，对话页面、仿真描述和
  `openem.em` 写的脚本都能用；求解器本身也不依赖 tidy3d 的版本，`td_readout` 之类还能在没有
  `scene/` 的环境里单独跑。
- **只有求解链路的少数模块能 import cupy**：`solver`、`device`、`device_tables`、`sources_setup`、
  `monitors_setup`、`dispersion_setup`、`pitch`、`coeffs`、`fusion`、`readout`
  （`setup_tables` 只是它们的再导出 shim），以及有限元的 `fem/gpu` 和 `fem/cudss`；`tfsf1d` 只在可选的
  GPU 路径里局部 import。
  其余模块（`model` `grid` `cpml` `waveform` `serialize` `flux` `fold` `normalize` `colocate`
  `td_readout` `shutoff` `apodization` `tfsf_oblique` `results` `units` `knobs`）只见 numpy，
  在没有 GPU 的机器上照样能 import 和测试——CI 就是这么跑的。`tests/test_no_cupy_leak.py` 锁住。

再加一条：**发射内核只经 `device.py`**。以后要换掉 cupy、或者把主循环搬进 C++，只改这一个文件；
`kernels/*.cu` 是真 CUDA C，可以直接被独立的 C++ 程序编译。

## 接入层怎么工作

进来的路有两条，落在不同的模块上：

- **`openem.install()` 之后的 `td.web.run(sim)`** → `nb/autograd_hook.py`。它在进程内建场景、
  调 `solver.run`、把结果组装成 `td.SimulationData`，**不落中间文件、不复用上次结果**。
  `web.Job` / `web.Batch` 的 `run` / `load` / `start` / `monitor` 同样换成本地替身，
  `estimate_cost` / `real_cost` 返回占位值，因为没有提交任何任务。
- **`openem.run(sim)`** → `nb/backend.py`。它把建好的场景交给 `solve_worker` 解出 `ours.npz`，再归一化
  并组装。工作目录默认是当前目录下的 `openem_runs/`（`OPENEM_WORK_DIR` 可改）。`OPENEM_SUBPROCESS=1` 时
  每次求解起一个子进程，场景先存成 `scene.npz` 给它读。

两条路都一样：显卡在算场的时候，`scene/mode_ahead.py` 另开几个进程解模式监视器要用的导波模式，
结果通过模式缓存交回来。处理器核数减 2 就是最多开几个（最多 8 个），`OPENEM_MODE_PROCS` 可改，0 是不开。

两条路出来的都是真正的 `td.SimulationData`，`sim_data.plot_field`、`sim_data["mon"].Ex`
这些下游 API 原样可用。

对话界面是第三条路，但到求解器之前就汇进了第二条：

```
一句话的需求
   │  ui/assistant.py                  语言模型追问、调用工具，写出仿真描述
   ▼
仿真描述（一段纯 JSON）
   │  spec.build()                     检查 → mesh.py 生成网格 → td.Simulation + 端口
   ▼
td.Simulation + 集总端口
   │  ui/studio.py                     preview() 画模型和网格；run() 调 rf.solve / openem.run
   ▼
S 参数、输入阻抗、场                   存进项目文件夹，页面画图，结果对话框读其中的数字
```

语言模型只出现在最上面那一步。从仿真描述往下，每一步都是确定的程序，同一份描述两次得到同一个结果。
整条路的说明在 [`chat.md`](chat.md)。

autograd 的逆设计走 `nb/autograd_hook.py`：tidy3d 的 `local_gradient` 模式自己加监视器、
自己造伴随源、自己组装梯度，执行只从「正向」和「伴随」两个口下去；钩子把这两个口换成 OpenEM，
梯度组装仍然是 tidy3d 那套。场和模式监视器的伴随源由 `nb/field_adjoint.py` 换成读数的严格转置；
设 `OPENEM_SHAPEGRAD=eps` 时，几何参数和介质参数的梯度由 `nb/shapegrad.py` 改走 ε 图扰动的离散链式法则
——它算的是**离散目标函数**的斜率，而不是连续形状导数的面积分。

## 开关

61 个 `OPENEM_*` 环境变量都在 `openem/knobs.py` 登记（默认值、类别、用途），分三类：

- `perf` 性能开关：切换后结果**逐位不变**，只影响速度和显存，每条都有哨兵测试守着；
- `policy` 口径开关：会改结果，只在对照实验里用；
- `debug` 诊断与计时打印，不改结果。

求解器侧和 `scene/`、`nb/` 侧的开关都经
`knobs.env` 现读，不是 import 时读一次。

对话界面连哪个语言模型，由另外三个环境变量决定（`OPENEM_LLM_MODEL`、`OPENEM_LLM_BASE_URL`、
`OPENEM_LLM_API_KEY`）。它们不是求解器的开关，不在这张表里，由 `ui/assistant.py` 在每次请求时现读。
