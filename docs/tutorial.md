# 上手教程

三步：平面波打介质板读通量并与解析公式对照、波导的模式源与模式监视器、对几何参数求梯度。每一步的代码都能
直接存成 `.py` 跑，输出是实跑贴回来的。

仿真用 OpenEM 自己的对象写，再交给 `openem.run`，在本地 GPU 上解：

```python
import openem
from openem import em

sim = em.Simulation(...)     # 结构、源、监视器
data = openem.run(sim)       # 结果，按监视器的名字取
```

类名、参数名和单位都和 Tidy3D 公开的接口一样：长度用 µm，频率用 Hz。**已经有 Tidy3D 的脚本或 notebook，一行都不用改**：
装上可选依赖 `pip install -e ".[gpu,tidy3d]"`，在开头调用一次 `openem.install()`，之后 `td.web.run`、`web.Batch`
和 autograd 的 `grad` 都在本地 GPU 上算。

**下面的数字是在什么环境上跑的**：单张 NVIDIA H800、cupy 13.3.0。换硬件末位会有差异。

---

## 第一步：平面波打介质板

厚 0.3 µm、ε=4（n=2）的无损平板泡在真空里；x/y 周期边界、z 两侧 PML；平面波从 −z 侧正入射，
平板前后各一个通量监视器，中间一个 xz 面的频域场监视器。完整文件是
[`examples/01_slab_planewave.py`](../examples/01_slab_planewave.py)。

```python
import numpy as np

import openem
from openem import em

C0 = 2.99792458e8          # 真空光速 m/s
LAM0 = 1.0                 # 中心波长 µm
N_SLAB, D_SLAB = 2.0, 0.3  # 平板折射率与厚度 µm


def analytic_transmission(freqs_hz):
    """空气/介质/空气单层薄膜、正入射的解析透射率（无损，故 T = 1 − |r|²）。"""
    lam_um = C0 / np.asarray(freqs_hz) * 1e6
    r1 = (1.0 - N_SLAB) / (1.0 + N_SLAB)          # 前界面；后界面是 −r1
    phase = np.exp(2j * (2 * np.pi * N_SLAB * D_SLAB / lam_um))
    r = (r1 - r1 * phase) / (1.0 - r1 * r1 * phase)
    return 1.0 - np.abs(r) ** 2


def main():
    f0 = C0 / (LAM0 * 1e-6)
    freqs = np.linspace(0.85 * f0, 1.15 * f0, 11)
    periodic = em.Boundary(plus=em.Periodic(), minus=em.Periodic())

    sim = em.Simulation(
        size=(0.6, 0.6, 3.0),
        grid_spec=em.GridSpec.uniform(dl=0.02),
        structures=[em.Structure(
            geometry=em.Box(center=(0, 0, 0), size=(em.inf, em.inf, D_SLAB)),
            medium=em.Medium(permittivity=N_SLAB ** 2))],
        sources=[em.PlaneWave(
            center=(0, 0, -1.0), size=(em.inf, em.inf, 0), direction="+",
            source_time=em.GaussianPulse(freq0=f0, fwidth=0.2 * f0))],
        monitors=[
            em.FluxMonitor(center=(0, 0, 1.0), size=(em.inf, em.inf, 0),
                           freqs=list(freqs), name="T"),
            em.FluxMonitor(center=(0, 0, -1.2), size=(em.inf, em.inf, 0),
                           freqs=list(freqs), name="R"),
            em.FieldMonitor(center=(0, 0, 0), size=(em.inf, 0, em.inf),
                            freqs=[f0], name="fxz"),
        ],
        run_time=4e-13,
        boundary_spec=em.BoundarySpec(x=periodic, y=periodic, z=em.Boundary.pml()))

    sim_data = openem.run(sim, task_name="slab_planewave")

    T = np.asarray(sim_data["T"].flux.values, dtype=float)
    R = -np.asarray(sim_data["R"].flux.values, dtype=float)   # 反射波朝 −z，通量为负
    T_ref = analytic_transmission(freqs)
    i0 = len(freqs) // 2                                      # 正中间就是 f0

    print()
    print(f"格数           : {np.prod(sim.grid.num_cells)}  {tuple(sim.grid.num_cells)}")
    print(f"T(λ=1µm)       : {T[i0]:.4f}   解析 {T_ref[i0]:.4f}")
    print(f"R(λ=1µm)       : {R[i0]:.4f}   解析 {1 - T_ref[i0]:.4f}")
    print(f"T+R 全频点     : min {(T + R).min():.4f}  max {(T + R).max():.4f}")
    print(f"|T−解析|/解析  : max {np.abs(T - T_ref).max() / T_ref.max():.2e}")
    Ex = np.asarray(sim_data["fxz"].Ex.values)
    print(f"xz 面 max|Ex|  : {np.abs(Ex).max():.4f}   数组形状 {Ex.shape}")


if __name__ == "__main__":
    main()
```

跑出来：

```
格数           : 156600  (30, 30, 174)
T(λ=1µm)       : 0.8310   解析 0.8373
R(λ=1µm)       : 0.1689   解析 0.1627
T+R 全频点     : min 1.0000  max 1.0000
|T−解析|/解析  : max 8.22e-03
xz 面 max|Ex|  : 64.5888   数组形状 (31, 1, 175, 1)
```

怎么读这几个数：

- **先看 T+R。** 无损介质，能量必须守恒，11 个频点上 T+R 都是 1.0000。这一条不过，
  后面所有数字都不用看了——它同时检查了源注入、两个通量面的口径和符号。
- **再看 T 对解析值。** 0.8310 对 0.8373，相对差 0.75%（全频点最大 0.82%）。这个差来自网格：
  `dl=0.02` µm，板内波长是 λ/n = 0.5 µm，一个波长只有 25 格。把 `dl` 改成 `0.01` 重跑，
  T = **0.8371**，解析 0.8373——离散误差按预期收敛掉了。
- **频域场的绝对值不用对着 1 看。** `max|Ex| = 64.6` 是按源谱归一化之后的量，大小取决于脉冲谱本身。

---

## 第二步：波导的模式源与模式监视器

ε=12.1 的硅条波导（宽 0.5 µm、厚 0.22 µm）在真空里，六面 PML；x=−0.6 µm 处一个 `ModeSource`
注入基模，x=+0.5 µm 处一个 `ModeMonitor`（2 个模式、3 个频点）和一个 `FluxMonitor`，
中间一个 `ModeSolverMonitor` 读模式本身。完整文件是
[`examples/02_waveguide_mode.py`](../examples/02_waveguide_mode.py)。

```python
import numpy as np

import openem
from openem import em

F0 = 1.934e14                 # ≈ 1.55 µm


def main():
    mode_spec = em.ModeSpec(num_modes=2)
    plane = dict(size=(0, 1.8, 1.4))
    sim = em.Simulation(
        size=(2.0, 2.4, 2.0),
        grid_spec=em.GridSpec.uniform(dl=0.05),
        structures=[em.Structure(
            geometry=em.Box(center=(0, 0, 0), size=(em.inf, 0.5, 0.22)),
            medium=em.Medium(permittivity=12.1))],
        sources=[em.ModeSource(
            center=(-0.6, 0, 0), **plane, direction="+", mode_index=0,
            mode_spec=em.ModeSpec(num_modes=1),
            source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        monitors=[
            em.ModeMonitor(center=(0.5, 0, 0), **plane, mode_spec=mode_spec,
                           freqs=[0.98 * F0, F0, 1.02 * F0], name="m"),
            em.FluxMonitor(center=(0.5, 0, 0), **plane, freqs=[F0], name="fl"),
            em.ModeSolverMonitor(center=(0.0, 0, 0), **plane, mode_spec=mode_spec,
                                 freqs=[F0], name="ms"),
        ],
        run_time=2e-13,
        boundary_spec=em.BoundarySpec.all_sides(em.PML()))

    sim_data = openem.run(sim, task_name="waveguide_mode")

    amps = sim_data["m"].amps.sel(direction="+")
    p_fwd = np.abs(np.asarray(amps.values)) ** 2          # (f, mode_index)
    flux = float(np.real(sim_data["fl"].flux.values[0]))
    n_eff = np.real(np.asarray(sim_data["ms"].n_eff.values)).ravel()

    print()
    print(f"格数              : {np.prod(sim.grid.num_cells)}  {tuple(sim.grid.num_cells)}")
    print(f"n_eff (f0)        : mode0 {n_eff[0]:.4f}   mode1 {n_eff[1]:.4f}")
    print(f"|amp+|² mode0     : " + "  ".join(f"{v:.4f}" for v in p_fwd[:, 0]))
    print(f"|amp+|² mode1     : " + "  ".join(f"{v:.3e}" for v in p_fwd[:, 1]))
    print(f"总通量 (f0)       : {flux:.4f}")
    print(f"|amp0|²/通量 (f0) : {p_fwd[1, 0] / flux:.4f}")


if __name__ == "__main__":
    main()
```

跑出来：

```
格数              : 294912  (64, 72, 64)
n_eff (f0)        : mode0 2.3884   mode1 1.3049
|amp+|² mode0     : 0.9998  0.9994  0.9988
|amp+|² mode1     : 1.123e-30  1.584e-30  1.438e-31
总通量 (f0)       : 0.9994
|amp0|²/通量 (f0) : 1.0000
```

怎么读：

- **n_eff 落在包层和芯层之间。** 芯层 √12.1 = 3.478，包层 1，基模 2.3884、一阶模 1.3049，
  基模更靠近芯层折射率——导波模式本该如此。
- **`|amp+|²` mode0 ≈ 1。** 直波导无损、无散射，注入多少功率就到达多少。三个频点从 0.9998 掉到
  0.9988，是带边的正常衰减。这个数同时说明模式源的注入幅值和模式分解的口径是一致的。
- **一阶模是 1e-30。** 源只注入 mode0，直波导不会把功率耦合到高阶模，剩下的就是数值零。
- **模式分解与坡印廷通量对得上。** 总通量 0.9994，`|amp0|²/通量 = 1.0000`。
- **换成 Tidy3D 的对象，数字会略有不同。** 这里界面处的介电常数由 OpenEM 自己平均。同一个结构写成 `td.Simulation`，
  并且装了 `tidy3d-extras`（Tidy3D 做这种平均的附加包），n_eff mode0 是 **2.3900**；网格加密一倍后，两边分别是 2.3787
  和 2.3794。如果把这种平均关掉（`subpixel=False`），得到的是 **2.5775**：波导厚 0.22 µm，在 `dl=0.05` 的网格上
  只有 4.4 格，按整格填充会把芯层算胖，n_eff 因此偏高。

---

## 第三步：对几个几何参数求梯度

场景：第二步那种硅波导，上方隔着一层空气放一小块硅。目标是传到右边监视器的基模功率 `|a|²`，参数有三个：
硅块的长度、宽度，以及它和波导之间的间隙。完整文件是 [`examples/04_gradient.py`](../examples/04_gradient.py)。

用法是写两个函数：`design(p)` 由参数造出仿真，`power(data)` 从结果算出一个实数。
`gradient.value_and_gradient` 返回目标值和它对每个参数的导数：

```python
import numpy as np

import openem
from openem import em, gradient

F0 = 1.934e14                             # ≈ 1.55 µm
START = {"length": 0.40, "width": 0.40, "gap": 0.10}      # µm
STEP = 0.0005                             # 差分的步长 µm


def design(p):
    length, width, gap = p
    silicon = em.Medium(permittivity=12.1)
    plane = dict(size=(0, 1.2, 1.2), mode_spec=em.ModeSpec(num_modes=1))
    return em.Simulation(
        size=(2.0, 1.8, 1.8), grid_spec=em.GridSpec.uniform(dl=0.025),
        structures=[
            em.Structure(geometry=em.Box(size=(em.inf, 0.5, 0.22)), medium=silicon),
            em.Structure(geometry=em.Box(center=(0, 0, 0.21 + gap), size=(length, width, 0.2)),
                         medium=silicon)],
        sources=[em.ModeSource(
            center=(-0.6, 0, 0), **plane, direction="+", mode_index=0,
            source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        monitors=[em.ModeMonitor(center=(0.6, 0, 0), **plane, freqs=[F0], name="out")],
        run_time=6e-13, shutoff=1e-7,        # 等场衰减干净，差分才可靠
        boundary_spec=em.BoundarySpec.all_sides(em.PML()))


def power(data):
    return abs(data["out"].amps.sel(direction="+", f=F0, mode_index=0).item()) ** 2


def main():
    start = np.array(list(START.values()))
    value, slope = gradient.value_and_gradient(design, start, power)
    ends = openem.run({f"{name} {sign:+d}": design(start + sign * STEP * row)
                       for name, row in zip(START, np.eye(3)) for sign in (1, -1)})
    print()
    print(f"透射功率    : {value:.6f}")
    print(f"{'每 µm':<9}:     伴随       差分")
    for name, by_adjoint in zip(START, slope):
        difference = (power(ends[f"{name} +1"]) - power(ends[f"{name} -1"])) / (2 * STEP)
        print(f"{name:<12}: {by_adjoint:>+9.4f} {difference:>+11.4f}")


if __name__ == "__main__":
    main()
```

跑出来：

```
透射功率    : 0.932444
每 µm     :     伴随       差分
length      :   -2.3017     -2.3154
width       :   -2.3696     -2.3827
gap         :   -0.1081     -0.1113
```

怎么读：

- **伴随一共只跑了两个仿真**：原来的一个，再加一个从监视器往回发同一个模式的。参数再多也是两个；
  差分则是每个参数两个，这里一共六个。
- **两列差不到 1%**；间隙那一项本身接近零，差 0.003。
- **长度和宽度的导数是负的**：在这个位置，把硅块缩短、变窄都能提高透射。

目标函数可以由模式振幅、通量、点线面体上的场、衍射级次组成，也可以用端口的量（`ports=gradient.Ports(...)`）和远场
（`far_fields=...`）。它依赖的数超过 4000 个时（比如整个面上的场），要用 `autograd.numpy` 来写，或者用 `slopes` 给出
它的导数。参数可以移动形状，也可以改变介电常数、电导率和色散极点的强度。理想导体的形状会变时，要打开共形处理
（`attrs={"openem": {"conformal": True}}`）。模式源和模式监视器所在的平面上不能有会变的东西。

**Tidy3D 的脚本**用它自己的 autograd 写法求梯度，不用改：调用 `openem.install()` 之后，`autograd.value_and_grad`
包住的 `td.web.run` 在本地 GPU 上跑正向和伴随。形状的导数默认用 Tidy3D 自己的面积分，它接近目标函数跨过整格的走势；
设环境变量 `OPENEM_SHAPEGRAD=eps`，就和上面一样对平均后的介电常数求导，得到网格上这一点的斜率。两者的差别和怎么选，
见下面的[常见问题](#tidy3d-脚本的形状梯度该用哪一种)。例子是
[`examples/05_tidy3d_script_gradient.py`](../examples/05_tidy3d_script_gradient.py)，它求的伴随梯度是 −1.676，
步长为一格的差分是 −1.700。

---

## 常见问题

### 抛了 `NotImplementedError`，是坏了吗

不是，是**故意的**。OpenEM 对不支持的物理一律 fail closed：场景构建器直接报错，不会悄悄换个
近似做法接着算。报错信息里会写清楚这个位置支持哪些类型，例如：

```
NotImplementedError: only PlaneWave / PointDipole / UniformCurrentSource / CustomCurrentSource /
CustomFieldSource / ModeSource / GaussianBeam / AstigmaticGaussianBeam / ThinLensBeam / TFSF are
supported, got ...
```

为什么这么设计：静默降级会让后面所有的偏差都归不到因——你分不清一个 8% 的差异是求解器的问题，
还是某处悄悄换了个近似。宁可停下。[功能](features.zh-CN.md)页的「支持范围」表列了全部支持项，表外的都会这样停。

有两种情况会**降级但打印出来**，不是报错：界面平均用不上的材料组合（比如非线性或时变的介质，正好在
色散介质的斜界面上）退回阶梯化（`[openem] the builder does not support subpixel
with this medium combination ...; rebuilding with subpixel=False`），以及 `LossyMetalMedium`：它在网格上
按理想导体阶梯化处理，表面的损耗按频段中点的表面电阻算（不随频率变，见[限制](limitations.zh-CN.md)）。
前一条会在 stdout 上说明。

`install()` 默认还有一道闸门：超过 8000 万格的仿真直接拒绝，防止误提巨型场景。真要跑大的，
用 `openem.install(max_cells=...)` 抬高上限。

只影响精细程度、求解器又用不上的设置（例如 `precision="double"`）不会报错，会打印一句说明，每种只打印一次。

### 场越来越大，提示求解发散了

先看有没有**金属薄膜或者各向异性很强的材料伸进 PML**。这些材料里有些波的相位和能量朝相反的方向走，PML 会把这样的波越放越大，
加厚几层没有用，换成 `em.StablePML()` 只对一部分有用。能解决的办法是把这几个面换成 `em.Absorber()`，或者让物体在 PML 之前结束。
OpenEM 发现场在增大时会打印这条建议，并且写明是哪个物体、碰到了哪几个方向的吸收层。如果没有这样的材料，它会提醒另一种情况：
波导里刚好低于截止频率的波，给吸收层加一点损耗就行（`em.PML(num_layers=30, loss=0.0007)`）。

### 显存不够

现象是 cupy 抛 `OutOfMemoryError`。能做的事，按性价比排：

1. **减格数**——加大 `dl` 或缩小仿真区。场数组随格数线性增长，这是最直接的一项。
2. **`symmetry` 目前省不了显存**。`td.Simulation(symmetry=...)` 声明的对称面，结果是按对称算对的，
   但推进的仍是整个区域，显存和时间都不会少。
3. **减频域监视器**。每个频点、每个分量、每个格子都要一份复数缓冲，宽频带的三维场监视器很吃显存。
   频点数和监视器体积都可以砍。
4. **`OPENEM_SUBPROCESS=1`**（只对 `openem.run(...)` 那条路有效，见下一条）。一个脚本里连着解几十个
   仿真时，进程内的显存不一定及时还回去；设了这个开关，每次求解起一个子进程，结束就还干净。
5. `install(max_cells=...)` 只是拒收的闸门，调大它不省显存。

### 工作目录和缓存：结果会被复用吗

要看你走的是哪条路，两条路行为不一样：

- **装了钩子之后的 `td.web.run`** 每次都真算。它在进程里直接建场景、跑求解器，不落中间文件，
  所以同一个仿真调两次就是解两次。
- **`openem.run(sim)`** 走的是另一条路（`nb/backend.py`），也是每次都真算，只是会在工作目录里留下
  `simulation.hdf5`（仿真本身）和 `ours.npz`（求解器的原始输出），同名任务再跑一次就覆盖。
  工作目录根由 `OPENEM_WORK_DIR` 指定，默认是当前目录下的 `openem_runs/`。
  这条路还认 `OPENEM_SUBPROCESS=1`：每次求解起一个子进程，长脚本里能及时把显存还回去；
  场景要先存成 `scene.npz` 给子进程读，上千万格的仿真会因此多花十几秒。

被复用的只有**波导模式**：两条路都会把解出来的模式存在磁盘上（日志里的 `mode cache hit / miss` 就是它），
结构、网格、频率都不变时直接读出来。`OPENEM_MODE_CACHE=0` 关掉，`OPENEM_MODE_CACHE_DIR` 指定存放位置。

### 模式监视器的频率很多，解模式要很久

每个频率要解一次特征值问题，截面上的格子越多越慢：几千个格子时一个频率约 0.1 秒，两万个格子时约 2 秒。
显卡在算场的时候，OpenEM 会另开几个进程先解这些模式，几十到一百个频率通常在场算完之前就解好了；
频率有几百上千个时，还是要等。模式随频率变化得很平缓，可以少解几个频率再插值：

```python
mode_spec = em.ModeSpec(num_modes=1, interp_spec=em.ModeInterpSpec.cheb(num_points=9))
```

进程数默认是处理器核数减 2、最多 8 个，`OPENEM_MODE_PROCS` 可改，设成 0 就不另开进程。

包里所有 `OPENEM_*` 开关都在 `openem/knobs.py` 登记了默认值和用途；性能类的开关切换后结果
逐位不变。

### 想把某一块的网格加密，怎么写

网格用 `em.GridSpec.auto(...)` 自动生成时，有三样东西可以加上去：

```python
grid_spec = em.GridSpec.auto(
    min_steps_per_wvl=20, wavelength=1.55,
    override_structures=[em.MeshOverrideStructure(        # 这个盒子里用 10 nm 的格子，仿真里没有这个物体
        geometry=em.Box(size=(0.4, 0.4, 0.3)), dl=(0.01, 0.01, 0.01))],
    snapping_points=[(0.123, None, None)],                # x = 0.123 处要有一条网格线
    layer_refinement_specs=[em.LayerRefinementSpec.from_layer_bounds(
        axis=2, bounds=(-0.05, 0.05), min_steps_along_axis=4)])   # 这一层沿 z 至少四格，金属的拐角附近自动加密
```

`sim.grid.boundaries` 是生成出来的网格线，`sim.num_time_steps` 是要跑的步数，提交之前都可以先看一眼。格子越小，时间步也
越小：全场最小的一格减半，步数就翻倍。

### 金、硅、二氧化硅这些常见材料，要自己填参数吗

不用。`em.material_library` 收了 27 种材料，光学常数都来自论文里发表过的公式，每种都写着出处和适用的频率范围：

```python
gold = em.material_library["Au"].medium                    # 色散介质，可以直接给 Structure 用
glass = em.material_library["FusedSilica"]["ZemaxSellmeier"]     # 指定用哪一套数据
print(em.material_library["Au"].variants["RakicLorentzDrude1998"].reference)
crystal = em.material_library["LiNbO3"].medium(optical_axis=2)   # 单轴晶体要说明光轴朝哪
```

没有收的材料，用 `em.Lorentz`、`em.Drude`、`em.Sellmeier` 或 `em.PoleResidue` 自己写；只知道某个频率上的 n 和 k，
用 `em.medium_from_nk`：介电常数的实部不小于 1 时得到 `Medium`，小于 1 时（金属）得到 `Drude`，有增益或者几乎没有损耗时得到 `Lorentz`。

金属层的界面默认按阶梯处理，界面会移到最近的网格线上。界面平行于网格的薄金属层，可以让它也参加平均，层厚就
不会差半格：

```python
sim = sim.updated_copy(subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()))
```

### 怎么求谐振频率和 Q 值

放一个点源和两三个记录时间信号的点，脉冲过后场还在振荡，从这段信号里找：

```python
from openem import resonance

ring = em.FieldTimeMonitor(center=(0.3, 0.1, 0), size=(0, 0, 0), fields=("Ez",), start=3 / fwidth, name="ring")
# ... 仿真里写 shutoff=0，让它跑满 run_time
signal = data["ring"].Ez
found = resonance.find(signal.t.values, [signal.values.ravel()], (0.9 * f0, 1.1 * f0))
print(found.freq, found.q, found.amplitude, found.error)
```

信号取两三个不在对称面上的点，免得正好落在某个模式的零点上。

### 几何参数的梯度，能用差分校验吗

能，但差分要做得仔细。网格是不动的，界面在格子里移动时，变的是那一格的介电常数，而且变得很陡：在 25 nm 的格子里，
硅的界面退 4 nm，这一格的介电常数就从 12.1 降到 4.4。所以：

- **步长要小。** 第三步里间隙的导数是 −0.11，用 4 nm 的步长去差分只能得到 0.001。
- **仿真要等场衰减干净。** 步长小，两次结果的差也小，`shutoff` 用默认的 1e-5 时误差会盖过它，第三步用的是 1e-7。
- **不要关掉界面处的平均**（`subpixel=False`）。关掉之后，界面在格子里移动时介电常数不变，差分得到的是 0。

`openem.gradient` 给出的是**网格上这个目标函数在这一点的斜率**。网格较粗时，界面每移动一格，目标函数会起伏一次，这一点的
斜率可能和整体趋势相反：上面的间隙就是这样，这一点是 −0.11，前后各看一格的趋势却是 +0.64。做优化时可以把
`value_and_gradient` 的 `step` 设成一格（这里是 0.025），它会取介电常数在这段距离上的平均变化，得到 +0.59；或者把网格加密。

### Tidy3D 脚本的形状梯度该用哪一种

`OPENEM_SHAPEGRAD` 有两种取法，回答的是两个问题：

- `mirror`（默认）：Tidy3D 自己的面积分。它接近目标函数跨过整格的走势，不反映格子里的起伏。
- `eps`：对平均后的介电常数求导，和上面的 `openem.gradient` 一样，是网格上这一点的斜率，和步长很小的中心差分一致；
  界面每移动一格目标函数起伏一次，这个起伏也算在里面。

下面是波导上的一个方块，把长度和宽度各移动两格，取 17 个点。「走势」是两端之差除以距离，后面两列是 17 个点上的
平均值，括号里是各点偏离平均值的均方根：

| 每微米格数 | 参数 | 走势 | `eps` | `mirror` |
|---|---|---|---|---|
| 20 | 长度 | 13.02 | 13.05（10.2） | 13.24（1.3） |
| 20 | 宽度 | −17.48 | −17.51（18.7） | −15.45（2.4） |
| 40 | 长度 | 15.07 | 15.09（8.1） | 15.25（0.4） |
| 40 | 宽度 | −18.58 | −18.63（17.6） | −16.61（1.5） |

所以做优化用默认的就行；要和中心差分核对，用 `eps`。**会变的物体伸进吸收层，或者离吸收层不到两格，要用 `eps`**：
面积分没有算吸收层里的那一段，一条穿过两侧吸收层的波导，宽度的导数偏大 14% 到 20%，介电常数的导数最多差 18%，
而 `eps` 和中心差分相差不到最大那个导数的 2%（每微米 10 格和 20 格；40 格时最多 5%）。遇到这种情况，默认的取法会给出警告。

### 还想看什么

- 128 本官方 notebook 的逐本对照结果：[validation.md](validation.md)
- 代码结构与模块职责：[architecture.md](architecture.md)
