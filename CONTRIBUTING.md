# 参与开发

## 先跑通测试

```bash
pip install -e ".[dev,tidy3d]"      # 不装 tidy3d 也能跑，和它对照的那些用例会跳过
pytest tests -q -p no:randomly
```

**一条都不该失败**，跳过一两百项是正常的：没有 GPU 时，要 CUDA 的用例会跳过；没装 tidy3d 时，和它的对象对照的用例会跳过；
另有一批用例要读外部的参考数据（`OPENEM_TABLEA`），还有一条要拿 tidy3d-extras（Flexcompute 的附加包）做对照。
GitHub 上的检查在两种环境里各跑一遍：装了 tidy3d 的，和没装的。

## 改动求解器代码的规矩

这个求解器的价值在于**它的输出与 Tidy3D 逐位对得上**（见 `docs/validation.md`）。所以任何改动都要回答一个问题：数值有没有变？

1. **只改结构、不改数值的改动**（重构、改名、抽函数）：跑 `tools/golden.py`，23 个小仿真必须与基线**按位相同**。

   ```bash
   python tools/golden.py run base      # 改之前生成基线（或用已有的）
   # …改代码…
   python tools/golden.py run mine
   python tools/golden.py compare base mine    # 末行必须是 GOLDEN_SAME
   ```

   浮点运算的顺序和结合方式不能动：`a*b + a*c` 不能写成 `a*(b+c)`，两次乘法不能合成一次，kernel 发射的顺序与实参不能变。这些都会改舍入。

2. **有意改数值的改动**（修 bug、改物理约定）：在提交信息和相关模块的 docstring 里写清楚改了什么约定、依据是哪次实测、影响哪些例子。判据以 Tidy3D 的输出为参考。

3. **不支持的功能一律 fail closed**：抛 `NotImplementedError`，不要静默降级。静默降级会让后面的偏差归因不到任何地方。

## 已知的非确定性

通量目标的伴随源会展开成几千个点偶极子，批量注入用 `atomicAdd`，float 求和次序不定，所以那类梯度**只能按容差比**（`golden.py` 里对应 case 已标 `~`）。模式目标的伴随源是 `ModeSource`，按位可复现。

## 代码风格

- Python ≥ 3.10，`ruff check openem tools --select F,E9` 必须干净。
- 代码里的注释和 docstring 一律用英文；README 中英双语，`docs/` 目前是中文。
- 模块边界见 `openem/__init__.py` 的 docstring：tidy3d 只在 `scene/` 与 `nb/` 里、输入是 Tidy3D 的对象时才 import（`normalize.py` 有一处例外），`device.py` 及少数几个模块才能 import cupy——`tests/test_no_tidy3d_leak.py` 与 `tests/test_no_cupy_leak.py` 锁着这两条。

## 提交

一个 commit 只做一件事，信息写清楚改了什么、为什么、怎么验的。
