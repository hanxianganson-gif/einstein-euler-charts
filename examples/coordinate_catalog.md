# Selected Einstein–Euler components

These formulas use signature $(-,+,+,+)$, $G=c=1$ and $\Lambda=0$. $E_{\mu\nu}=G_{\mu\nu}-8\pi T_{\mu\nu}$, $D^\nu=\nabla_\mu T^{\mu\nu}$ and $N=\nabla_\mu(n\,u^\mu)$.

The accompanying script computes the components and verifies each displayed residual against its compact form by exact symbolic subtraction.

## Dynamical spherical metrics in areal radius

### Advanced coordinates

For $ds^2=-AB^2dv^2+2B\,dv\,dr+r^2d\Omega^2$, the fields depend on $(v,r)$ and $B>0$. Choose $U=u^v>0$, which fixes $u^r=(AB^2U^2-1)/(2BU)$. A radial constraint is

$$E_{rr} = - 8 \pi B^{2} U^{2} \left(e + p\right) + \frac{2 B_{r}}{B r}.$$

### Polar–areal coordinates

Let $ds^2=-\alpha^2dt^2+X^2dr^2+r^2d\Omega^2$ with $\alpha(t,r),X(t,r)>0$. For fluid at rest relative to the slices, $u=\alpha^{-1}\partial_t$. Define $m=r(1-X^{-2})/2$. The time-time residual gives the mass constraint $m_r=4\pi r^2 e$.

$$E_{tt} = \alpha^{2} \left(- 8 \pi e + \frac{2 m_{r}}{r^{2}}\right).$$

## Schwarzschild exterior in three charts

Let $M>0$, $r>2M$, $0<\theta<\pi$, $w=\sqrt{2M/r}$ and $f=1-2M/r$. The stationary fields $e(r),p(r),n(r)$ are the proper energy density, pressure and number density. Primes denote $d/dr$. For radial free fall from rest at infinity, $u^r=-w$ in all three charts.

The Schwarzschild metric has $G_{\mu\nu}=0$. Inserting matter tests the coordinate dependence of the residuals on this fixed vacuum geometry. With nonzero matter these fields generally fail the coupled equations.

| Chart | Time component of velocity | Covariant Einstein residual |
| --- | --- | --- |
| Schwarzschild | $u^{t}=\frac{1}{f}$ | $E_{tr}=- \frac{8 \pi w \left(e + p\right)}{f}$ |
| Ingoing Eddington–Finkelstein | $u^{v}=\frac{1}{w + 1}$ | $E_{vr}=8 \pi \left(- p + \frac{e + p}{w + 1}\right)$ |
| Ingoing Painlevé–Gullstrand | $u^{T}=1$ | $E_{Tr}=- 8 \pi p w$ |

The scalar number divergence and the radial Euler component simplify to the following pair in all three charts. The same radial coordinate is used in each case, so the contravariant radial component is preserved.

$$N = - w \left(\frac{3 n}{2 r} + n'\right).$$

$$D^r = e' w^{2} + p' + \frac{3 w^{2} \left(e + p\right)}{2 r}.$$

K. Martel and E. Poisson derive the coordinate systems in [Regular coordinate systems for Schwarzschild and other spherical spacetimes](https://arxiv.org/abs/gr-qc/0001069).

## FLRW in cosmic and conformal time

The fluid is comoving. The spatial slices have constant curvature parameter $k$ and scale factor $a>0$. The spherical chart uses $1-kr^2>0$. Take $dt=a\,d\eta$. Denote the rates by $H=a_t/a$ and $\mathcal H=a_\eta/a$.

### Cosmic time

$$E_{tt} = 3 H^{2} - 8 \pi e + \frac{3 k}{a^{2}}.$$

$$D^{t} = 3 H \left(e + p\right) + e_{t}.$$

### Conformal time

$$E_{\eta\eta} = 3 \mathcal H^{2} - 8 \pi a^{2} e + 3 k.$$

$$D^{\eta} = \frac{3 \mathcal H \left(e + p\right) + e_{\eta}}{a^{2}}.$$

## Bianchi I in comoving Cartesian coordinates

Here $ds^2=-dt^2+a_x(t)^2dx^2+a_y(t)^2dy^2+a_z(t)^2dz^2$, the homogeneous fluid has $u=\partial_t$, and $H_i=\dot a_i/a_i$, $Q_i=\ddot a_i/a_i$. These are selected components with arbitrary positive scale factors and time-dependent functions $e,p,n$. Setting the residuals to zero gives the corresponding field equations.

$$E_{tt} = H_{x} H_{y} + H_{x} H_{z} + H_{y} H_{z} - 8 \pi e.$$

$$E_{xx} = - a_{x}^{2} \left(H_{y} H_{z} + Q_{y} + Q_{z} + 8 \pi p\right).$$

$$D^t = \dot{e} + \left(e + p\right) \left(H_{x} + H_{y} + H_{z}\right).$$

$$N = \dot{n} + n \left(H_{x} + H_{y} + H_{z}\right).$$

The $yy$ and $zz$ equations follow by cyclic permutation of the spatial indices. All three spatial Euler residuals vanish for these comoving data.

## Polarized Gowdy in conformal and double-null coordinates

The transverse metric is $e^{2b}(e^{2c}dy^2+e^{-2c}dz^2)$. The fields $a,b,c,e,p$ depend on the two longitudinal coordinates. Define $P=E_{yy}/g_{yy}-E_{zz}/g_{zz}$. Isotropic pressure cancels from this difference for longitudinal flow.

### Conformal coordinates

The longitudinal metric is $e^{2a}(-dt^2+dx^2)$.

$$\frac{e^{2a}}{2}P = 2 b_{t} c_{t} - 2 b_{x} c_{x} + c_{tt} - c_{xx}.$$

### Double-null coordinates

Take $q=t-x$, $s=t+x$, so $g_{qs}=-e^{2a}/2$. For rapidity $\eta(q,s)$ take $u^q=e^{-a-\eta}$ and $u^s=e^{-a+\eta}$.

$$\frac{e^{2a}}{8}P = b_{q} c_{s} + b_{s} c_{q} + c_{qs}.$$

The null focusing constraint couples longitudinal fluid motion to curvature.

$$E_{qq} = 4 a_{q} b_{q} - 2 b_{qq} - 2 b_{q}^{2} - 2 c_{q}^{2} - 2 \pi \left(e + p\right) e^{2 a + 2 \eta}.$$

The conformal metric and polarization equation appear in Barnes, LeFloch, Schmidt and Stewart, §3, equations (3.1) and (3.16). [Journal article](https://doi.org/10.1088/0264-9381/21/22/003)
