# OpenEM 的功能细节

[English](features.md) · [简体中文](features.zh-CN.md)

## 30 秒上手

平面波正入射打一块 0.3 µm 厚、ε=4 的介质板，用通量监视器读透射：

```python
import openem
from openem import em

f0 = 2.998e14                          # 1 µm
periodic = em.Boundary(plus=em.Periodic(), minus=em.Periodic())
sim = em.Simulation(
    size=(0.6, 0.6, 3.0),
    grid_spec=em.GridSpec.uniform(dl=0.02),
    structures=[em.Structure(
        geometry=em.Box(center=(0, 0, 0), size=(em.inf, em.inf, 0.3)),
        medium=em.Medium(permittivity=4.0))],
    sources=[em.PlaneWave(
        center=(0, 0, -1.0), size=(em.inf, em.inf, 0), direction="+",
        source_time=em.GaussianPulse(freq0=f0, fwidth=0.2 * f0))],
    monitors=[em.FluxMonitor(center=(0, 0, 1.0), size=(em.inf, em.inf, 0),
                             freqs=[f0], name="T")],
    run_time=4e-13,
    boundary_spec=em.BoundarySpec(x=periodic, y=periodic, z=em.Boundary.pml()))

sim_data = openem.run(sim)
print("transmission =", float(sim_data["T"].flux.values[0]))
```

```
transmission = 0.8310067544691807
```

同一块板，解析的单层薄膜公式给 0.8373。`examples/01_slab_planewave.py` 是这个仿真的 11 频点版本，
还会打印反射和能量守恒；[`docs/tutorial.md`](tutorial.md) 把它、模式源和求梯度各讲了一遍。

`openem.run` 接受一个仿真、一个列表或者 `{名字: 仿真}` 字典。中间文件会留在磁盘上，下次可以直接用，教程里有说明。

**给 Tidy3D 写的脚本**装上 `tidy3d` 这个可选依赖后不用改就能跑：调用 `openem.install()` 之后，`td.web.run(sim)`、
`web.Batch`、`web.Job` 和它的 autograd 接口求梯度都在本地 GPU 上算；查询成本的接口返回一个占位数，因为没有提交任何任务。
不想改动 Tidy3D 的函数，也可以直接把 `td.Simulation` 交给 `openem.run(sim)`，拿回来的是 `td.SimulationData`。

## 网站与本地界面

[mingdianliu.github.io/OpenEM](https://mingdianliu.github.io/OpenEM/) 上有：一个在浏览器里运行的二维 FDTD 交互演示，
带全部配对数字的验证结果，缩放与收敛实验，以及能生成可直接运行脚本的场景搭建器。在仓库克隆目录里运行 `openem serve`，
会在 `127.0.0.1:8765` 打开同一套页面，搭建器还可以直接在你的 GPU 上运行场景并画出结果。本地服务器只接受它自带的场景模板和
经过校验的数值参数，也只接受同源请求。

## 对话界面、端口和网格生成

`openem serve` 还带一个对话页面（`/chat.html`），在一台机器上把整个流程走完：

1. **描述。** 用一句话说出要仿真什么，比如「在 1.6 mm 厚的 FR-4 上做一个 2.45 GHz 的贴片天线」。语言模型会追问缺的
   信息，然后写出一份**仿真描述**：一段纯 JSON，里面是物体、材料、端口或激励源、计算区域、边界和网格设置。
2. **检查网格。** OpenEM 按描述生成网格，在三个剖面上把模型和网格线一起画出来，另有可以旋转、缩放、剖开的立体视图，同时给出网格数、最小和最大的
   网格尺寸、时间步长。
3. **运行。** 点一下按钮，在这台机器上求解：有 GPU 就用 GPU；没有的话设 `OPENEM_ENGINE=cpu` 用 CPU
   （一个天线从几秒变成几分钟）。
4. **问结果。** S 参数、输入阻抗、端口电压和场分布都会画出来，描述里要了远场的话还有方向图、增益和辐射效率；
   第二个对话框根据这次运行的数据回答问题，比如谐振在哪里、−10 dB 带宽多宽、某个频率的阻抗是多少、
   和上一次运行比变了什么；想看哪几条曲线就让它画，两次运行可以画在一张图里比。
5. **调到目标。** 在第一个对话框里说结果要调到哪里。语言模型会读最近一次运行，改尺寸并说明改了什么、
   为什么，然后请你再运行一次。

项目、每次运行和对话记录都是 `./openem_projects` 下面的文件夹（`openem serve --data` 可以换位置）。除了发给
语言模型的对话内容，没有任何数据离开这台机器。语言模型由你自己配置，走的是大多数服务商和本地模型服务都提供的
chat-completions 接口：

| 环境变量 | |
|---|---|
| `OPENEM_LLM_MODEL` | 模型名。不设的话两个对话框不可用，贴片天线表单、自带示例和描述编辑器照常能用 |
| `OPENEM_LLM_BASE_URL` | 接口地址，默认 `https://api.openai.com/v1` |
| `OPENEM_LLM_API_KEY` | 密钥，以 bearer token 的形式发送，不会写到硬盘上；用本地模型服务时不用设 |
| `OPENEM_LLM_PROVIDER` | 默认是 `api`，也就是上面那种接口。设成 `codex` 就改走 Codex 命令行工具，用它自己的登录（`codex login`），不需要密钥；设成 `command` 就每回答一次运行一遍 `OPENEM_LLM_COMMAND` 里的命令行。后两种方式下 `OPENEM_LLM_MODEL` 可以不设 |

语言模型碰不到这台机器。它只能调用十一个工具：写入或读取仿真描述、按教科书公式设计贴片天线、读已经跑完的
运行（汇总、一条曲线、曲线上的某个点、方向图的一个切面、穿过一个面的功率、周期结构的衍射级次），以及在对话里画一张曲线图
（一次运行的，或者两次运行放在一起比）。它写的描述是数据，OpenEM 会逐项
检查，不会被当成代码执行。它也不能开始运行。Codex 命令行工具自己能做的事更多
（执行命令、读文件、上网），所以 OpenEM 启动它时把这些都关掉，发现它用了其中任何一样，这次回答就作废；
关掉了哪些见 [`docs/chat.md`](chat.md)。

页面背后的几块东西也可以单独在 Python 里用：

- **集总端口**（`openem.rf`）：跨在两个导体之间的电压源加串联电阻，微带线和贴片天线就是这样馈电的。
  `rf.solve` 给出 S 参数、输入阻抗和驻波比，并能导出 Touchstone 文件；`rf.solve_together` 在一次运行里
  同时激励多个端口，每个端口可以有自己的幅度、相位和延时，阵列天线和双馈的圆极化天线就是这样馈电的。
- **波端口**（`openem.rf.WavePort`）：把矩形波导、圆波导、同轴线、微带线或共面线的一个模式直接送进结构，
  S 参数以这个模式为参考，和集总端口可以用在同一个仿真里，也可以用 `rf.solve_together` 一起激励。波导也可以从仿真区域外面给天线馈电，算远场时
  不计波导内部的场。`PortData.step_reflection` 由 S 参数算出阶跃信号的反射和沿线的阻抗，用来找连接器、
  拐角这类不连续的位置；`rf.between` 用少数几个频率的结果算出一条平滑的曲线。接在传输线上的波端口还给出
  这条线在各个频率的特性阻抗（`reference_impedance`），`s_referred_to(50)` 把 S 参数换算成在 50 Ω 系统里测到的值。
  `attenuation` 是这个模式在波导里每米衰减多少，介质和金属壁的损耗都算在内，和一次运行里两个端口之间实际损耗的
  差别不到 0.5%。
- **电路网络**（`openem.network`）：把传输线、电阻、电感、电容，以及已知 S 参数的部件（来自仿真或 Touchstone
  文件）按节点接在一起，算出整个网络的 S 参数。比如连接器或拐角用仿真算，长得没法仿真的走线用理想传输线代替。
- **读入其他软件的模型**（`openem.migrate`）：`python -m openem.migrate model.mph -o model.json` 把 COMSOL
  模型转成 OpenEM 的描述，包括几何、材料、壁面、端口和频率，并列出每个特征怎么处理。COMSOL 6.3 或更高版本保存的
  `.mph` 里有建好的几何，导入的实体和零件库里的零件也在里面。做过参数扫描的文件里，存的是扫描最后一个值的几何；
  导入时会发现这一点，按模型现在的参数重新画，有画不了的步骤就停下来，提示在 COMSOL 里重新构建几何再保存。其他版本可以在 COMSOL 里另存为“Model File for Java”
  （`model.java`），几何按里面的步骤重新画。转不了的特征会报错，不会悄悄漏掉。目前能读带端口的模型、平面波照射的周期单元、平面波照射的物体
  （也可以放在基板这类分层介质上）、光束或平面波从开放的一侧射进来的模型、放在开放空间里的物体（用边界元的
  模型），以及求特征频率和在时域里求解的模型；除了三维模型，也能读平面模型（转成一格厚）和轴对称模型（转成旋转体的
  四分之一）。时域研究的频段取它输出结果用的频率，没写的话就按脉冲的频谱来定。公开的 181 个射频和波动光学模型里，有 84 个能完整转换：82 个只凭文件就行，1 个要用
  `--study 3` 取它的第三个研究，1 个的文件里没有写频率，要用 `--band` 给出频段。研究里关掉的物理场和特征不会放进模型，
  报告里会写明。用导入时自动生成的网格计算，84 个都能算出结果：64 个和官方页面一致（频率相差不到 0.5%，增益或 S 参数
  相差约 0.3 dB 以内，或者整条曲线平均相差不到 0.03），17 个趋势相同但差别大一些，另外 3 个的页面上没有可以对照的
  数字。带参数扫描或优化的模型，转换后只有
  第一组参数或初始设计。查找模型的面需要 `pip install gmsh`。`model.java` 导入的几何文件（`.mphbin`、`.mphtxt`）
  和工程放在一起就会自动读入。文件里没有的其他几何（比如零件库里的零件），以及目前画不了的特征，可以用
  `--geometry all.mphbin` 给出整个几何：任何版本的 COMSOL 都能用这种格式导出整个几何（几何 > 导出），曲面是精确的，还带着
  COMSOL 自己的域编号和面编号。`--shape imp1=body.mphbin` 只给出某个特征的结果。这两个选项也可以用 STEP 文件。没有装 Gmsh 时，
  可以把 COMSOL 的网格导出成文本（网格 > 导出，勾选“导出选择”），用 `--geometry mesh.mphtxt` 读入：平面、圆柱面、
  圆锥面和球面会还原成原来的形状，其他曲面和网格一样细。这些文件也可以直接跟在工程文件后面写在命令行里，
  或者在 `openem serve` 的页面上一起选中导入，转换报告会显示在对话里。材料的介电常数如果按公式、函数或者
  Drude–Lorentz 模型随频率变化，会转成一张表；函数的数值写在单独的文本文件里时，把那个文件和模型放在一起就能读到。
- **导入 HFSS 设计**：可以从绘制设计的 PyAEDT 脚本转过来：`python -m openem.migrate design.py`，支持几何体、薄片、集总端口、
  波端口、边界条件、求解设置和扫频，驱动求解和本征模求解都可以。用 PyEDB 一层一层画的电路板也能一起转过来，包括层与层之间的
  端口。脚本只读取，不运行。3D 组件、导入的 CAD 文件和已有工程里的内容不在脚本里，所以转不了。HFSS 保存的工程文件也能直接读：
  `python -m openem.migrate project.aedt`（`.aedtz` 也可以），变量、材料，做过合并、相减、复制、平移和扫掠的几何体，
  以及端口和边界条件所在的面都会一起转过来。导入的实体、3D 组件、带圆弧或样条的折线和有限阵列会报错，SBR+、Q3D
  这类 OpenEM 不求解的设计也会报错。脚本和 `.aedt` 文件还可以在 `openem serve` 的页面上导入。
- **随频率变化的材料**（在描述里写 `"permittivity_table"`）：每行写频率或波长，以及介电常数的实部和虚部，测量值和公式
  算出来的值都可以。两种求解器都用几个带阻尼的谐振项之和来代替这张表，这些项在任何频率都不会放出能量；搭建时的
  说明里会写出它和表最多差多少。
- **横截面上的模式**（在描述里写 `"modes": {"axis": "z"}`）：不做时域仿真，直接给出光纤、波导或电缆里能传播的
  模式的等效折射率、群折射率、每米损耗、有效面积和特性阻抗。
- **谐振**（`openem.resonance`，或者在描述里写 `"resonances": {}`）：给出一个频段里所有谐振（本征模）的频率和
  Q 值，谐振腔、滤波器、光子晶体、周期单元和微环都可以用。
- **网格生成**（`openem.mesh`、`openem.scene.meshing`）：每个界面上都有一条网格线，每种材料里按每波长多少格
  来定网格尺寸，薄层可以指定最少几格，相邻两格的尺寸比不超过 1.4；薄金属片和有电阻的薄膜，边缘附近的
  网格线位置经过调整，让它们在网格上的等效宽度和画的一样。
- **远场**（`openem.farfield`）：由包住结构的一个长方体表面上的场，算出方向图、方向性系数、增益和辐射效率，
  有地板时按镜像原理处理。结构放在透明衬底上时，`farfield.over_substrate` 给出向空气和向衬底两侧辐射的场。
- **散射**：描述里可以写只充满物体周围一个长方体的平面波，长方体外面就只剩散射场；由远场算出各个方向的雷达
  散射截面，以及散射、吸收和消光截面。背景可以是任何无损耗的介质。
- **人体组织吸收的功率**（`openem.sar`）：有损耗的物体每单位体积从场里吸收的功率，以及在给定质量（比如 1 g、10 g）的
  立方体里平均的比吸收率（SAR）。组织表面附近的规则比 IEC/IEEE 62704-1 简单，模块开头写明了差别。
- **高斯光束**：描述里可以写正入射或斜入射的高斯光束，束腰放在光束上任意位置，截面可以是圆的，也可以沿一个方向处处相同。
- **周期结构**：描述里可以写斜入射的平面波、相控阵相邻单元之间的相位差（得到的是单元在扫描状态的阵列里的
  反射），还可以记录每个衍射级次的功率和角度；GPU 和 numpy 两个求解器都支持。
- **弯曲的导体**（`openem.scene.conformal`）：描述的 `mesh` 里写 `"conformal": true`，球、圆柱、斜放的
  金属块就按表面实际切过网格的位置来算，不再当成台阶（Dey 和 Mittra 的共形方法）。同样的网格下，导体球后向
  散射的均方根误差（ka = 0.8–7.7）从 8.7% 降到 0.6%，时间步数多 43%。有损耗的金属按真实表面算损耗
  （`openem.scene.cut_loss`）：直径 24 格时，圆柱腔和球形腔的品质因数差不到 1%，同轴线的损耗差 0.7%
  （在网格上取不同位置的均方根，最差 1.9%）。表面旁边的介质可以是色散的。默认不开。
- **导体的外棱**（`openem.scene.corners`）：在 `"conformal": true` 之外再写 `"corners": true`，金属长方体和多边形
  外棱附近的场就按它在那里真实的样子（越靠近棱越强）来算，不再当成一格之内处处相同。夹在两块地板之间、宽度是厚度
  10 倍的金属条，厚度方向 1 格和 4 格时，电容的误差从 3.8% 和 0.6% 降到 0.14% 和 0.02%，损耗从偏低 26% 和 16%
  变成只差 0.8% 和 0.2%。默认不开。在网格上斜放的金属条、旁边的格子比厚度宽得多的薄铜箔、三条棱相交的顶点，这三种
  情况效果差一些（见[限制](limitations.zh-CN.md)）。时间步和共形处理一样，步数多 43%。
- **大尺寸的散射体**（`openem.scene.wavespeed`）：网格上的波比真实的波慢一点，物体越大，相位误差积累
  得越多。在仿真里写 `attrs={"openem": {"compensate_wave_speed": True}}`（`openem.em` 和 Tidy3D 的仿真都
  可以），程序就在略低一点的频率上记录场，那里网格上的波长正好等于真实波长，结果仍按你要的频率给出。每
  波长 20 格时，半径 4 个波长的导体球，远场误差从 7.2% 降到 1.8%，计算量不变；半径 2 个波长、折射率 1.5
  的介质球从 34% 降到 14%，剩下的误差来自球内部的波，这一项不修正。默认不开，可以配合场、通量和远场投影
  监视器使用。
- **subpixel 平均**（`openem.mixing`）：被界面切开的网格取什么介电常数，由 OpenEM 自己来算。没装
  `tidy3d-extras` 或者没有它的许可时用的就是这个，设 `OPENEM_SUBPIXEL=native` 可以强制使用。
  倾斜或弯曲的表面会让电场的三个分量互相影响。设 `OPENEM_AVERAGING=tensor`，更新电场时就把这种影响算进去
  （`openem.slanted`），不再让每个分量各算各的。空气里放折射率 3.46 的物体，和精确值比：转了 45 度的平板，每个波长 17 格，
  最低的导波频率从差 2.2% 变成差 0.5%；排成点阵的小球，半径 3 格，小球增加的介电常数从差 13.4% 变成差 3.5%；误差随
  格子大小的平方下降。打开以后，只被平面切开的格子也按一层一层叠起来算，更新电场时不多花时间。侧壁没有落在网格线上时，
  这一点有用：竖直侧壁的底下硅、玻璃、空气三种材料碰在一起，那里的静电场有精确解，从底角到方框边上取 8 格，
  电势从差 0.29%～0.32% 变成差 0.08%～0.10%。默认不开，因为每个波长 12 到 20 格时，圆环和球反而是原来的办法更准：
  它的误差和网格的误差正好一正一负，抵消了大半；单独一根波导的有效折射率也是这样。打开以后运行时间多 11% 到 26%，有一个 3200 万格的例子多了 50%。它只管没有损耗、没有色散的
  介质，其他材料还是原来的办法；打开时不能算梯度。

页面、描述格式和这几块东西的说明在 [`docs/chat.md`](chat.md)。

## 有限元

`openem.fem` 用有限元解同一个仿真，一次解一个频率：

```python
from openem import fem
result = fem.run(sim, ports, freqs=np.linspace(1e9, 5e9, 9))    # 和 rf.solve 一样，得到 openem.rf.PortData
data = fem.run(sim)                                             # 平面波或模式源：场、通量、远场
found = fem.modes(sim, near=9.7e9, count=3)                     # 谐振频率和 Q 值
```

单元是边可以弯曲的四面体，用一到三阶的边元；支持集总端口、波端口、同轴线的环形端口、集总元件、实际金属的表面和薄片、
吸收层和对称面，频率可以低到 1 Hz。网格用 Gmsh 生成（`pip install gmsh`），方程组用 cuDSS 在显卡上解
（`pip install nvidia-cudss-cu12`）；两个都是可选的，没有显卡时用 scipy 解小模型。它适合细节很小或者导体表面弯曲的结构、
很强的谐振，也可以用来核对 FDTD 的结果；默认的求解器仍然是 FDTD。对话页面上点一下就能换求解器，
描述里写 `"solver": "fem"` 也一样，结果的格式不变。模式监视器要放在模式源的那段波导上。
开始解之前会拿网格和画的图核对一遍，Gmsh 弄丢了哪个物体，就报错写出它的名字。见 [`docs/finite_elements.md`](finite_elements.md)。

## 支持范围

| | |
|---|---|
| **介质** | `Medium`（可带 `conductivity`）、所有能归约成 `PoleResidue` 的色散介质（`Lorentz`、`Drude`、`Sellmeier`、`Debye`，以及逐格变化的 `CustomPoleResidue`、`CustomLorentz`、`CustomDrude`、`CustomSellmeier`）、`CustomMedium`、`AnisotropicMedium`（对角）、`FullyAnisotropicMedium`（全张量，阶梯化）、结构上的 `PECMedium`、`LossyMetalMedium`（按理想导体放进网格，表面按频段中点的表面电阻损耗功率；加上 `HammerstadSurfaceRoughness` 或 `HuraySurfaceRoughness` 就算粗糙表面）、没有厚度的薄片（`Medium2D`、`PEC2D`、`Graphene`，折算成一层格子里的等效材料；仿真描述里写材料的 `sheet_resistance`，单位是欧姆每方，就是一层电阻膜）、`PMCMedium`、时变介质（`modulation_spec`）、非线性介质（`nonlinear_spec`：`NonlinearSusceptibility`、`KerrNonlinearity`、`TwoPhotonAbsorption`，后者包括它产生的自由载流子；`openem.em` 里还有让光倍频的 `SecondOrderSusceptibility`）。`openem.em` 里的介质还可以有磁性：相对磁导率 `permeability`（一个数，或者每个轴一个数），用 `magnetic_conductivity` 表示磁损耗；磁导率也可以随频率变（`Lorentz`、`Drude`、任意 `PoleResidue`），或者是静磁场里的铁氧体 `Ferrite`。同一个仿真里可以同时有好几种。`em.material_library` 收了光学常数以公式形式发表过的金属、玻璃和晶体 |
| **形状** | `Box`、`Sphere`、`Cylinder` 和 `PolySlab`（侧壁可以倾斜）、`TriangleMesh`、`GeometryGroup`、`GeometryArray`、`ClipOperation`、`Transformed` |
| **网格** | `UniformGrid`、`CustomGrid`、`CustomGridBoundaries`、`QuasiUniformGrid`、`AutoGrid`，可以加 `override_structures`、`snapping_points` 和 `layer_refinement_specs` |
| **边界** | `PML` / `StablePML`（CPML）、`Absorber`、`Periodic`、`BlochBoundary`、`PECBoundary`、`PMCBoundary`、镜像对称面（`symmetry`），以及只吸收一种波或一个模式的吸收面：外壁上的 `ABCBoundary` 和 `ModeABCBoundary`、区域内部的 `InternalAbsorber`，还有模式源周围的 `PECFrame` |
| **源** | `PlaneWave`（正入射与斜入射；斜入射可以固定沿表面的波矢，也可以在整个频段里固定角度；可以铺满整个截面，也可以只从一块矩形发出）、`ModeSource`（弯曲波导、和截面斜交的波导也可以）、`PointDipole`、`UniformCurrentSource`、`GaussianBeam`、`AstigmaticGaussianBeam`、`ThinLensBeam`、`TFSF`（任意角度，也可以放在分层介质里）、`CustomFieldSource`、`CustomCurrentSource`，这些源可以混着用 |
| **集总元件** | `LumpedResistor`、`CoaxialLumpedResistor`，以及带 `RLCNetwork` 或 `AdmittanceNetwork` 的 `LinearLumpedElement` |
| **端口** | 集总端口（`openem.rf.LumpedPort`），以及把波导、电缆或传输线的一个模式送进结构的波端口（`openem.rf.WavePort`，只用于 `openem.em` 的仿真），两种可以混用：S 参数、集总端口的输入阻抗、几个端口同时激励、对阶跃或脉冲的响应、Touchstone 导出 |
| **监视器** | `FluxMonitor`（面或盒）、`FluxTimeMonitor`、`FieldMonitor`、`FieldTimeMonitor`、`ModeMonitor`、`ModeSolverMonitor`、`ModeTimeMonitor`、`PermittivityMonitor`、`MediumMonitor`、`AuxFieldTimeMonitor`（自由载流子）、`DiffractionMonitor`、和光束的重叠（`GaussianOverlapMonitor`、`AstigmaticGaussianOverlapMonitor`、`ThinLensOverlapMonitor`）、一组散点上的场和介电常数（`PointCloudFieldMonitor`、`PointCloudPermittivityMonitor`）、`DipoleEmissionMonitor`，以及远场投影监视器（按角度、远处的平面、k 空间，还有 `DirectivityMonitor`；二维仿真也可以用） |
| **梯度** | 用 `openem.em` 写的仿真由 OpenEM 自己的离散伴随求（`openem.gradient`）：凡是移动形状，或者改变介电常数、电导率、色散极点强度的参数，以及 `CustomMedium` 里的每个数值，都能求；目标函数可以由模式振幅、通量、点线面体上的场、衍射级次、端口的量（S 参数、电压、阻抗）和远场组成。`td.Simulation` 走 Tidy3D autograd 接口背后的伴随：介电常数、电导率、`CustomMedium` 的逐格像素，以及 `Box` / `Cylinder` / `PolySlab` / `GeometryGroup` 的几何参数 |

这张表之外的东西一律 fail closed——场景构建器直接抛 `NotImplementedError`，不会悄悄换个别的做法。
