# OpenEM

[English](README.md) · [简体中文](README.zh-CN.md) · [网站](https://mingdianliu.github.io/OpenEM/)

**开源电磁仿真：从天线到光子器件。** 用自己的话描述一个器件，或者用 Python 写出来，或者直接导入 COMSOL、HFSS
工程。OpenEM 会生成网格，在一块 NVIDIA 显卡上求解麦克斯韦方程组，给出 S 参数、场分布和辐射方向图。

![OpenEM 算出的贴片天线和它的辐射方向图](docs/images/patch_antenna.png)

## 有什么特色

- **一个模型，两种求解器。** 时域方法（FDTD）一次就能算完很宽的频段。有限元适合弯曲的金属、细小的结构和尖锐的谐振。
  两种求解器用同一个模型，结果可以互相验证。
- **助手帮你建模。** 缺什么信息它会先问，然后设好源、端口和网格，还能解释结果、调整设计。我们用 30 个任务测试，
  两个语言模型各跑 180 次，全部做对（[怎么测的](evaluation/README.md)）。
- **原来的工程可以带过来。** 能读 COMSOL 和 HFSS 的工程文件，并逐项说明每个设置怎么处理的。COMSOL 公开的 181 个射频和
  波动光学模型，有 84 个能完整转换。用 OpenEM 自动选的网格计算，其中 64 个的结果和官方页面一致，17 个接近。
  为 Tidy3D 写的脚本和 notebook 不用改就能跑。
- **一块显卡就很快。** 在一块 NVIDIA H800 上，每秒更新 190 亿到 280 亿个网格，是最快的开源 FDTD 求解器之一
  （[测速](benchmarks/README.md)）。
- **按梯度自动优化。** 多算一次，就能知道结果随器件所有尺寸和材料怎么变化，可以用来自动优化设计。
- **全部开源，限制写明。** 代码、测试和结果都公开。遇到不支持的功能会直接报错，已知的限制都写出来。

## 开始使用

```bash
git clone https://github.com/mingdianliu/OpenEM
cd OpenEM
pip install -e ".[gpu]"           # 还要运行 Tidy3D 脚本时，装 ".[gpu,tidy3d]"
```

需要 Python 3.10 以上，和一块支持 CUDA 12 的 NVIDIA 显卡，不用编译。没有显卡时，设置 `OPENEM_ENGINE=cpu`，可以用处理器
算小模型。

**在浏览器里用，不写代码**

```bash
openem serve        # 网址是 127.0.0.1:8765
```

打开「对话」页面，载入自带的例子，或者直接说你要算什么。页面会把模型和网格画成三维图，算完后画出结果。助手需要接入一个
语言模型（[怎么接](docs/features.zh-CN.md#对话界面端口和网格生成)）；没有模型，其他功能照样能用。

**用 Python**

```python
from openem import antennas, rf, spec

patch = antennas.patch_antenna(2.45e9, 4.3, 1.6e-3)   # 频率、板材的介电常数和厚度
b = spec.build(patch["description"])                  # 生成网格和端口
data = rf.solve(b.sim, b.ports, b.freqs)              # 求 S 参数
data.to_touchstone("patch.s1p")
```

也可以用 `openem.em` 一个一个地写出各个物体，见[教程](docs/tutorial.md)。

**从 COMSOL 或 HFSS 导入**

```bash
pip install gmsh
python -m openem.migrate model.mph -o model.json      # COMSOL 6.3 或更高版本：模型文件
python -m openem.migrate model.java -o model.json     # COMSOL：另存为「Model File for Java」
python -m openem.migrate project.aedt -o model.json   # HFSS：工程文件
```

对话页面也能直接读这些文件。

**运行 Tidy3D 的脚本**

```python
import openem
openem.install()        # 之后 td.web.run、Batch 和梯度都在本机的显卡上算
```

## 能算什么

| | |
|---|---|
| **天线和阵列** | 输入阻抗、增益、效率、方向图，以及人体组织吸收的功率；一次最多算过 256 个单元同时激励的阵列 |
| **电路和互连** | 传输线、滤波器、耦合器、过孔和接头的 S 参数，包括板材和真实金属的损耗 |
| **波导和谐振腔** | 模式、截止频率、损耗、谐振频率和品质因数，也支持铁氧体 |
| **光子器件** | 波导、耦合器、微环、光栅、光子晶体和超透镜，支持色散和非线性材料 |
| **周期表面** | 超表面、频率选择表面和阵列单元，任意角度入射，给出各个衍射级次 |
| **散射** | 金属和介质物体的雷达散射截面和远场，可以在自由空间里，也可以放在多层介质上 |

材料、形状、源、端口和监视器的完整列表见 [`docs/features.zh-CN.md`](docs/features.zh-CN.md)。

## 怎么知道结果是对的

| 和什么比 | 数量 | 结果 |
|---|---|---|
| 公式、实测和另一个求解器 | 285 | 网格足够细时，50 Ω 传输线的阻抗和公式差 0.25%。同样的网格上，条形偶极子、条形单极子和贴片天线的谐振频率和 openEMS 相差不到 0.05%。 |
| COMSOL 和 HFSS 的公开例子 | 196 | 100 个一致，85 个接近，9 个还没对上，2 个页面只有图片。 |
| Tidy3D 的例子 notebook | 128 | 81 本一致，23 本在放宽的范围内一致，24 本只有优化过程走的路线不同。另有 12 本[暂未列入，原因写在表后](docs/validation.md)。 |

每一类对比怎么做的，见 [`docs/checks.zh-CN.md`](docs/checks.zh-CN.md)。算例和结果都在 [`validation/`](validation/README.md)，
没对上的也列在里面。

## 限制

- 一次仿真只用一块显卡，要放得进显存。
- 不算热、力学和半导体里的载流子输运。
- 频段特别宽时，比如 1 MHz 到 10 GHz，最低的那些频率只是估计值。OpenEM 会提示从哪个频率往上结果可信，更低的频率请单独作为一个频段来算。

完整列表见 [`docs/limitations.zh-CN.md`](docs/limitations.zh-CN.md)，用结果做决定之前请先看一遍。

## 文档

| 先看这些 | |
|---|---|
| [教程](docs/tutorial.md) | 三个 Python 例子，从一块平板到求梯度 |
| [对话页面和仿真描述](docs/chat.md) | 助手、模型的 JSON 格式、端口和网格 |
| [有限元](docs/finite_elements.md) | 什么时候用、支持什么、怎么实现的 |
| [功能](docs/features.zh-CN.md) · [限制](docs/limitations.zh-CN.md) | 全部细节 |

| 验证和速度 | |
|---|---|
| [验证和速度说明](docs/checks.zh-CN.md) | 每一类对比的说明 |
| [验证算例](validation/README.md) | 传输线、电路、天线、周期结构、COMSOL 和 HFSS 的例子 |
| [128 本 notebook](docs/validation.md) | 每本一行，另有[全部数字](docs/comparisons/)和[用时](docs/performance.md) |
| [测速](benchmarks/README.md) · [助手测试](evaluation/README.md) | 和其他开源求解器比速度；助手的 30 个任务 |

| 参与开发 | |
|---|---|
| [代码结构](docs/architecture.md) · [贡献说明](CONTRIBUTING.md) | 代码怎么组织，改代码要守的规则 |

## 许可证与引用

GPL-3.0-or-later，见 [LICENSE](LICENSE)。如果在工作中用到 OpenEM，请按 [CITATION.cff](CITATION.cff) 里的信息引用。

OpenEM 是独立的研究项目，和 HFSS、COMSOL Multiphysics、Tidy3D 的开发方 Ansys、COMSOL、Flexcompute 没有隶属关系，也没有得到
它们的背书。
