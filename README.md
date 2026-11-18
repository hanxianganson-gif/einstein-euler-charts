# Einstein–Euler in local coordinates

一个用 SymPy 推导四维理想流体 Einstein–Euler 分量的 Python 库。输入度规、归一化四速度、共动总能量密度和压强，即可得到该坐标下的符号方程。也可以给出同一时空的坐标变换，让库同时变换度规与流体，重新推导各分量。输出是微分方程的左端。要得到某个时空的物理解，还需要状态方程、初始或边界数据及相应的求解过程。

## 开始使用

解压后在包含 `pyproject.toml` 的目录运行。运行库需要 Python 3.10 或更新版本以及 SymPy 1.14。为得到可复现的符号结果，本包在 Python 3.12、SymPy 1.14.0 上做了验证。

```console
python -m pip install .
python -m unittest discover -s tests -v
```

可先打开 [已运行的中文 notebook](examples/coordinate_walkthrough.ipynb)，其中依次推导 Gowdy 双零约束、比较同一股尘埃在两个坐标下的非零残差、复查相同辐射宇宙在两种时间坐标中的解。运行 notebook 需要在同一 Python 环境中有 Jupyter；运行包及单元测试只需要 SymPy。[显式分量表](examples/coordinate_catalog.md) 可以单独阅读。下面的脚本可重新生成表中的公式。

```console
python examples/coordinate_catalog.py
python examples/gowdy_null.py
```

## 一个会返回方程的最小例子

取三个相互独立的正尺度因子和线性状态方程。空间各向异性的 Bianchi I 在这个坐标系里给出一条很短的能量方程。

```python
import sympy as sp
from einstein_euler import EinsteinEuler, components
from einstein_euler.charts import bianchi_i

t, x, y, z = coords = sp.symbols("t x y z", real=True)
ax, ay, az = [sp.Function(name, positive=True)(t) for name in ("a_x", "a_y", "a_z")]
epsilon = sp.Function("epsilon")(t)
w = sp.Symbol("w", real=True)
g = bianchi_i(coords, (ax, ay, az))
fluid = EinsteinEuler(g, (1, 0, 0, 0), epsilon, w * epsilon)
energy_equation = sp.Eq(fluid.euler_residual[0], 0, evaluate=False)
print(energy_equation)
all_rows = components(fluid, include_zeros=True)
print(sp.latex(all_rows["E[t,t]"]))
```

写成 $H_i=\dot a_i/a_i$ 后，时间分量是 $\dot\epsilon+(\epsilon+p)(H_x+H_y+H_z)=0$。若要指定任意状态方程，可将压强换成符号表达式，例如 `sp.Function("P")(epsilon)`。

## 内置的度规与坐标

每一个构造函数的第一个参数都是按表格顺序排列的四个坐标符号。其余参数是 SymPy 表达式，例如 $a(t)$ 需写成 `sp.Function("a")(t)`。正尺度因子、坐标范围和所选时间方向要与物理问题一致。

| 几何或度规族 | 坐标及顺序 | 模块和函数 |
| --- | --- | --- |
| 一般动力学球对称 | 进阶 EF $(v,r,\theta,\phi)$；polar–areal $(t,r,\theta,\phi)$ | `spherical.spherical_advanced(coords,A,B)`、`spherical.polar_areal(coords,lapse,radial_scale)` |
| 固定 Schwarzschild | 标准 $(t,r,\theta,\phi)$；入射 EF $(v,r,\theta,\phi)$；入射 PG $(T,r,\theta,\phi)$ | `charts.schwarzschild(coords,M)`、`charts.ingoing_eddington_finkelstein(coords,M)`、`charts.ingoing_painleve_gullstrand(coords,M)` |
| FLRW | 宇宙时 $(t,r,\theta,\phi)$；共形时 $(\eta,r,\theta,\phi)$ | `charts.flrw_cosmic(coords,a,k)`、`charts.flrw_conformal(coords,A,k)`，其中 $A(\eta)=a(t(\eta))=dt/d\eta$ |
| 对角 Bianchi I | 共动 Cartesian $(t,x,y,z)$ | `charts.bianchi_i(coords,(a_x,a_y,a_z))` |
| Polarized Gowdy | 纵向共形 $(t,x,y,z)$；双零 $(q,s,y,z)$，$q=t-x$, $s=t+x$ | `gowdy.gowdy_conformal(coords,a,b,c)`、`gowdy.gowdy_double_null(coords,a,b,c)` |

模块均在 `einstein_euler` 下。原球对称项目的自由函数 $A(v,r),B(v,r)$ 可直接用 `spherical_advanced` 输入。取 $A=1-2M/r, B=1$ 则得到固定的 Schwarzschild 入射 EF 度规。一般的时变 $A,B$ 需要自己的坐标变换。

## 自定义坐标、度规和流体

- **换坐标。** 写出旧坐标关于新坐标的表达式 $x=X(q)$。构造 `change = CoordinateChange(old_coords, new_coords, old_as_new)`，调用 `new_model = change.transform(model)`。若 $J^\mu{}_i=\partial_i X^\mu$，库使用 $g'=J^\top(g\circ X)J$、$u'=J^{-1}(u\circ X)$、$\epsilon'=\epsilon\circ X$。压强及粒子数密度同样作为标量变换。可以用 `change.covariant_2`、`change.contravariant_vector`、`change.scalar` 分别对照两套坐标下的结果。
- **输入新度规。** 用 `Chart(coords, metric)` 输入协变矩阵 $g_{\mu\nu}$。度规和流体可以依赖全部四个坐标。已有 $3+1$ 数据时，可用 `from einstein_euler.adm import adm_chart`，再调用 `adm_chart(coords, lapse, shift, spatial_metric)` 得到同一个四维接口；shift 取上指标 $\beta^i$。
- **输入物质。** `EinsteinEuler(chart, velocity, energy_density, pressure, number_density=n, cosmological_constant=L, coupling=kappa)`。速度取上指标；默认检查 $g(u,u)=-1$。若归一化只在另外给出的符号关系下成立，可以在自行验证后显式设置 `assume_normalized=True`。时空采取 $(-,+,+,+)$，默认 $\Lambda=0$、$\kappa=8\pi$。
- **导出分量。** `chart.christoffel[i,j,k]` 为 $\Gamma^i{}_{jk}$，`chart.ricci[i,j]`、`chart.einstein[i,j]` 取下指标。模型的 `einstein_residual[i,j]` 为 $G_{ij}+\Lambda g_{ij}-\kappa T_{ij}$，`euler_residual[j]` 为 $\nabla_i T^{ij}$，`number_residual` 为可选的 $\nabla_i(nu^i)$。 `components(model, include_zeros=True)` 返回 10 个引力分量、4 个流体分量以及给定 $n$ 时的一个粒子数分量。分量的个数按指标对称性统计。默认省略已被符号化简识别为零的项。每一项都可用 `sp.latex` 转为 LaTeX。
- **公共定义域。** 同一几何的两套表达式须在可逆、光滑的共同坐标域比较。静态 Schwarzschild 到入射 EF、PG 的预置时间变换用外区分支 $M>0,\ r>2M$；直接的 EF 和 PG 度规可覆盖未来视界。FLRW 球坐标的径向表达式要求 $1-kr^2>0$。一般输入的号差、局部可逆性和时间方向由使用者按坐标域确定。

## 验证与来源

测试逐分量比较两条路线。一条先在原坐标中导出张量、再做坐标变换，另一条直接在新度规上重算。对未满足 Einstein–Euler 方程的测试数据，两路仍须给出相同的非零残差。另有平直辐射 FLRW 精确解、各向异性 Bianchi I 刚性流体精确解、Schwarzschild 真空、一般 FLRW 的 Friedmann 方程及 Gowdy 文献分量作为基准。固定 Schwarzschild 度规上人为放入有质量流体的例子只用于残差比较。

可选的 [OGRePy 对照脚本](examples/compare_ogre.py) 以原项目的张量运算独立构造 Gowdy 的 $G+\Lambda g-8\pi T$、$\nabla T$ 和 $\nabla(nu)$。在运行库的同一环境另装 OGRePy 1.3.1 后可执行 `python examples/compare_ogre.py`。

- Burtscher & LeFloch，动力学球对称，广义 Eddington–Finkelstein 坐标。[原文](https://arxiv.org/abs/1411.3008)
- Neilsen & Choptuik，polar–areal 坐标和相对论流体。[原文](https://doi.org/10.1088/0264-9381/17/4/302)
- Martel & Poisson，Schwarzschild 外区及入射 EF、PG 的变换。[原文](https://arxiv.org/abs/gr-qc/0001069)
- Barnes, LeFloch, Schmidt & Stewart，polarized Gowdy，原坐标式 (3.1)、(3.9)–(3.19)。本包通过 $q=t-x, s=t+x$ 推导双零分量。[原文](https://doi.org/10.1088/0264-9381/21/22/003)
- D. Tong，宇宙时下的流体守恒和 Friedmann 方程，§4.6 式 (4.211)–(4.213)。[讲义](https://www.damtp.cam.ac.uk/user/tong/gr/grhtml/S4.html)
