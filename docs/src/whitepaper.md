# White paper: thermo-hydro-mechanics in SFEM.jl

This paper introduces the physical model first and then explains how it is implemented. The aim is that every equation can be found again in the source code.

## 1. Physics

### 1.1 The porous medium

Rock or soil consists of a solid skeleton and pores. The pores take up the volume fraction $\varphi$ (porosity) and contain water, and possibly gas. Three fields describe the state of the medium:

| field | unknown | balance equation |
|:--|:--|:--|
| displacement | $\mathbf{u}$ [m] | momentum: all forces are in equilibrium |
| temperature | $T$ [K] | energy: heat is conserved |
| pore pressure | $p$ [Pa] | mass of the pore water |

Assumptions:

- small strains, plane strain ($\varepsilon_{33}=0$), no inertia
- solid and water have the same temperature at each point
- the gas has a constant pressure and no weight (Richards assumption). $p$ is measured relative to it: $p>0$ is pressure, $p<0$ is suction
- water vapour is not considered

**Signs:** stresses and strains are positive in tension, the pore pressure is positive in compression.

### 1.2 Momentum balance

The total stress $\boldsymbol\sigma^{tot}$ is in equilibrium with the weight:

```math
\nabla\cdot\boldsymbol\sigma^{tot} + \varrho\,\mathbf{b} = \mathbf{0},
\qquad
\boldsymbol\sigma^{tot} = \boldsymbol\sigma - \alpha_B\,\chi\,p\,\mathbf{I}
```

Skeleton and water share the load. The skeleton carries the *effective stress* $\boldsymbol\sigma$, the water carries the rest. The Biot coefficient $\alpha_B$ describes how much of the pore pressure acts on the skeleton. In unsaturated pores, only a part of it acts, which is expressed by Bishop's parameter $\chi$.

Only the effective stress deforms the skeleton:

```math
\boldsymbol\sigma = \boldsymbol\sigma_0 + \mathbb{C} : \left(\boldsymbol\varepsilon - \boldsymbol\varepsilon^{pl} - \boldsymbol\alpha_T\,\Delta T\right),
\qquad
\boldsymbol\varepsilon = \tfrac12\left(\nabla\mathbf{u} + \nabla\mathbf{u}^T\right)
```

with the initial stress $\boldsymbol\sigma_0$, the elastic stiffness $\mathbb{C}(E,\nu)$, the plastic strain $\boldsymbol\varepsilon^{pl}$ and the thermal expansion $\boldsymbol\alpha_T\Delta T$ since the reference state.

**Plasticity.** The von Mises stress cannot exceed the yield stress $\sigma_y$. With the stress deviator $\mathbf{s}$:

```math
q = \sqrt{\tfrac32\,\mathbf{s}:\mathbf{s}} \le \sigma_y,
\qquad
\dot{\boldsymbol\varepsilon}^{pl} = \dot\lambda\,\frac{3}{2}\frac{\mathbf{s}}{q}
```

There is no hardening. $\sigma_y=\infty$ gives a linear elastic material.

### 1.3 Mass balance of the water

The mass of the pore water changes if water flows in or out:

```math
\underbrace{r\left(S\,\alpha_B\,\dot\varepsilon_v + S^2 s\,\dot p + (\varphi + p\,S\,s)\,\dot S - S\,\beta\,\dot T\right)}_{\text{pores change}}
+ \underbrace{S\,\varphi\left(\beta_{p}\,\dot p - \beta_{T}\,\dot T\right)}_{\text{density changes}}
+ \nabla\cdot(r\,\mathbf{q}) = Q_H
```

The equation is divided by the constant reference density $\varrho_w$. $r$ is the density relative to it:

```math
r = 1 + \beta_{p}\,(p-p_{w0}) - \beta_{T}\,(T-T_{w0})
```

The terms in the order of their appearance: the skeleton is compressed ($\varepsilon_v$: volumetric strain), the grains are compressed, the saturation $S$ changes, the grains expand, and finally water is compressed or expands.

The flux follows Darcy's law, with the permeability $k$, the viscosity $\mu$ and gravity $\mathbf{g}$:

```math
\mathbf{q} = -\frac{k_r(S)\,k}{\mu}\left(\nabla p - \varrho_w\,r\,\mathbf{g}\right)
```

**Unsaturated pores.** Suction $p_c=-p>0$ empties the pores and makes them less permeable (van Genuchten and Mualem):

```math
S_e = \left(1 + \left(\frac{p_c}{p_b}\right)^{n}\right)^{-m},\quad n=\frac{1}{1-m},
\qquad
S = S_{res} + (S_{max}-S_{res})\,S_e
```

```math
k_r = \sqrt{S_e}\,\left(1-\left(1-S_e^{1/m}\right)^m\right)^2,
\qquad
\chi = S^{\,\chi_S}
```

For $p\ge0$, $S=S_{max}$ and $k_r=1$.

### 1.4 Energy balance

Heat is stored, conducted and carried along by the flowing water:

```math
(\varrho c)_m\,\dot T + c_w\,\varrho_w\,r\,\mathbf{q}\cdot\nabla T - \nabla\cdot(\lambda_m\,\nabla T) = Q_T
```

The properties of the medium are volume averages of solid ($s$) and water ($w$):

```math
\begin{aligned}
\varrho &= (1-\varphi)\,\varrho_s + \varphi\,S\,r\,\varrho_w\\
(\varrho c)_m &= (1-\varphi)\,\varrho_s c_s + \varphi\,S\,r\,\varrho_w c_w\\
\lambda_m &= (1-\varphi)\,\lambda_s + \varphi\,S\,\lambda_w
\end{aligned}
```

### 1.5 What acts on what

Each row is a balance equation, each column a field that influences it:

| | displacement $\mathbf{u}$ | temperature $T$ | pressure $p$ |
|:--|:--|:--|:--|
| **momentum** | stiffness | thermal expansion, weight | effective stress, weight |
| **energy** | not considered | conduction, storage | advection, saturation |
| **mass** | compression of the pores | expansion of water and grains, density | flow, storage |

Two effects are typical for a heated clay rock. The water expands more than the pores, so heating raises the pore pressure. And because clay is almost impermeable, this pressure takes centuries to disappear.

### 1.6 Boundary and initial conditions

On each boundary, either the unknown itself is given (Dirichlet) or the traction, the heat flux or the water flux (Neumann). Without any condition, the boundary is free of tractions, insulated and impermeable.

A rock mass is already under stress before anything is built. Therefore, computations usually have two phases: first the equilibrium under gravity, then the process of interest. See [the guide](guide.md#Computations-in-two-phases).

### 1.7 Symbols and parameters

| symbol | meaning | in `MatPars` | in `porousMedium` |
|:--|:--|:--|:--|
| $E,\ \nu,\ \sigma_y$ | elasticity, yield stress | `E`, `ν`, `σy` | the same |
| $\alpha_T$ | linear thermal expansion of the skeleton | `α_Tx`, `α_Ty`, `α_Tz` | `α_T` |
| $\varrho$ | density of the saturated medium | `ϱ` | from `ϱ_s`, `ϱ_w` |
| $c$ | specific heat capacity of the saturated medium | `c_p` | from `c_s`, `c_w` |
| $\lambda$ | thermal conductivity of the saturated medium | `k_x`, `k_y` | from `λ_s`, `λ_w` |
| $k/\mu$ | permeability / viscosity | `k_Hx`, `k_Hy` | `k`, `μ` |
| $\varphi$ | porosity | `φ` | `φ` |
| $\alpha_B$ | Biot coefficient | `α_B` | `α_B` |
| $s$ | storage by compression of the grains | `S` | $(\alpha_B-\varphi)(1-\alpha_B)/K$ |
| $\beta$ | storage by expansion of the grains | `β` | $3\alpha_T(\alpha_B-\varphi)$ |
| $\beta_p,\ \beta_T$ | compressibility and expansion of the water | `β_wp`, `β_wT` | the same |
| $p_{w0},\ T_{w0}$ | state in which the density is $\varrho_w$ | `p_w0`, `T_w0` | the same |
| $m,\ p_b$ | van Genuchten | `vG_m`, `vG_p` | the same |
| $S_{res},\ S_{max}$ | limits of the saturation | `S_res`, `S_max` | the same |
| $\chi_S$ | exponent of Bishop's parameter | `χ_S` | the same |

The bulk modulus is $K=E/(3(1-2\nu))$. With constant density ($\beta_p=\beta_T=0$), $s$ and $\beta$ can also contain the compressibility and the expansion of the water.

## 2. Discretization

### 2.1 Space

The balance equations are multiplied by test functions and integrated by parts. The fields are interpolated on triangles, $\mathbf{u}=\mathbf{N}_u\hat{\mathbf{u}}$, $T=\mathbf{N}_T\hat{\mathbf{T}}$, $p=\mathbf{N}_p\hat{\mathbf{p}}$. With $\mathbf{m}=(1,1,0)^T$ and $\boldsymbol\varepsilon=\mathbf{B}\hat{\mathbf{u}}$, the residuals (internal minus external part) are

```math
\begin{aligned}
\mathbf{R}_u &= \int \mathbf{B}^T\left(\boldsymbol\sigma - \alpha_B\,\chi p\,\mathbf{m}\right) dV - \int \mathbf{N}_u^T\varrho\,\mathbf{b}\,dV - \int \mathbf{N}_u^T\,\bar{\mathbf{t}}\,dA\\
\mathbf{R}_T &= \int \mathbf{N}_T^T\left((\varrho c)_m\frac{T-T_n}{\Delta t} + c_w\varrho_w r\,\mathbf{q}\cdot\nabla T\right) + \nabla\mathbf{N}_T^T\,\lambda_m\nabla T\ dV - \int \mathbf{N}_T^T Q_T\,dV - \int \mathbf{N}_T^T\,\bar q_T\,dA\\
\mathbf{R}_p &= \int \mathbf{N}_p^T\,\frac{\Delta m}{\Delta t} - \nabla\mathbf{N}_p^T\,r\,\mathbf{q}\ dV - \int \mathbf{N}_p^T Q_H\,dV - \int \mathbf{N}_p^T\,\bar q_H\,dA
\end{aligned}
```

Here, $\Delta m$ is the change of the water mass from section 1.3 within the time step, divided by $\varrho_w$. $\bar q_T$ and $\bar q_H$ are positive if heat and water flow in.

Shape functions of order 1, 2 and 3 are available. The displacements should have a higher order than the pressure, e.g. `p2p1`. With equal orders, the pressure oscillates if the medium is almost undrained.

### 2.2 Time

Backward Euler: rates are replaced by differences to the last converged step $n$, everything else is evaluated at the end of the step. The method is stable for every step size and of first order. The first step after a sudden load must not be too small, otherwise the pressure oscillates in space (about $\Delta t \ge h^2/(6c_v)$, with the element size $h$ and the coefficient of consolidation $c_v$).

### 2.3 Return mapping

For the strain of the current iteration, a trial stress is computed with the plastic strain of the last converged step. If $q^{tr}>\sigma_y$, the deviator is scaled back to the yield surface:

```math
\Delta\lambda = \frac{q^{tr}-\sigma_y}{3G},\qquad
\mathbf{s} = \frac{\sigma_y}{q^{tr}}\,\mathbf{s}^{tr},\qquad
\boldsymbol\varepsilon^{pl} = \boldsymbol\varepsilon^{pl}_n + \Delta\lambda\,\frac32\frac{\mathbf{s}^{tr}}{q^{tr}}
```

The iteration always starts from the last converged step and never from the last iteration. The result of a step therefore does not depend on the path of the Newton iteration. The tangent is the derivative of exactly this algorithm (*consistent tangent*):

```math
\mathbb{C}^{ep} = K\,\mathbf{m}\mathbf{m}^T + 2G\,\frac{\sigma_y}{q^{tr}}\left(\mathbf{I}_{dev} - \mathbf{n}\mathbf{n}^T\right),\qquad \mathbf{n}=\frac{\mathbf{s}^{tr}}{\lVert\mathbf{s}^{tr}\rVert}
```

### 2.4 Newton's method

All fields are solved together (*monolithic*):

```math
\begin{pmatrix}
\mathbf{K}_{uu} & \mathbf{K}_{uT} & \mathbf{K}_{up}\\
 & \mathbf{K}_{TT} & \mathbf{K}_{Tp}\\
\mathbf{K}_{pu} & \mathbf{K}_{pT} & \mathbf{K}_{pp}
\end{pmatrix}
\begin{pmatrix}\Delta\hat{\mathbf{u}}\\ \Delta\hat{\mathbf{T}}\\ \Delta\hat{\mathbf{p}}\end{pmatrix}
= -\begin{pmatrix}\mathbf{R}_u\\ \mathbf{R}_T\\ \mathbf{R}_p\end{pmatrix}
```

The empty block is the influence of the deformation on the heat, which is neglected. The iteration has converged if the residual of each process is smaller than $10^{-10}$ relative to its own forces, or if the increments are negligible. Each process is measured on its own because forces, heat and water have different units.

## 3. Implementation

### 3.1 Main idea

> A process is a type. Its physics are a few short functions at one integration point. Everything else is written once for all processes.

```julia
abstract type LinearElasticity <: Process; end
abstract type HeatConduction   <: Process; end
abstract type HydraulicFlow    <: Process; end
```

A `Domain` receives a tuple of processes, e.g. `(mechanics,)` or `(mechanics, heat, hydraulics)`. The combination is part of the type. Julia compiles an own version of the element routine for each combination, without branches for processes that are not used.

### 3.2 Where to find what

| file | content |
|:--|:--|
| `Elements/processes.jl` | residuals and tangent blocks of all processes: sections 1 and 2.1 |
| `Elements/elementstiffness.jl` | stress and consistent tangent: section 2.3 |
| `Elements/fluid.jl` | saturation, permeability, density: section 1.3 |
| `Elements/matrices.jl` | Jacobian, $\mathbf{B}$ matrix |
| `Elements.jl` | elements, state variables, `MatPars`, `porousMedium` |
| `Domains.jl` | time loop, Newton's method, equilibrium, postprocessing |
| `Domains/assembler.jl` | sparse matrix |
| `Setup.jl`, `MeshReader.jl` | from the mesh to the processes |

### 3.3 From the equation to the code

At each integration point, `ipFields` collects all quantities in a named tuple `ip`: strain, temperature, pressure, gradients, shape functions, material. The physics then read like the equations. The residual of the energy balance:

```julia
Rint = (heatCapacity(ip)*(ip.ΔT-ip.ΔT_prev)/ip.Δt + advection(ip))*ip.𝐍T + ip.grad𝐍T*(𝐤*ip.gradT)
```

The matrix consists of blocks. `ipBlock(P1, P2, ip)` is the derivative of the residual of `P1` with respect to the unknowns of `P2`, and `iscoupled(P1, P2)` tells whether this block exists. Blocks which are zero are neither computed nor stored.

**A new process** needs `ndofsNode`, `ipFields`, `ipForces`, its own `ipBlock` and `updateTrialStates!`, plus `iscoupled` and `ipBlock` for each coupling. Assembly and Newton's method work without changes, provided that the result fields and the boundary condition of the new process are added in `Domains`.

### 3.4 Elements on the stack

Number of nodes, integration points and dimensions are parameters of the element type, e.g. `Tri{2,6,7,12}`. With [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl), all matrices of an element have a fixed size that is known to the compiler. It unrolls the loops, and the element routine does not allocate memory. The elements are integrated in parallel with threads.

One practical consequence: loads are ordinary functions such as `bodyforceT(x, matpars, actt)`. If they use a global variable, it should be `const`.

### 3.5 State variables

Stress and plastic strain are stored for each integration point and time step. The iteration writes trial values only. They are copied to the history after convergence, which is how the path independence of section 2.3 is ensured. If a step does not converge, nothing is stored, and all previous results remain valid.

### 3.6 Assembly and solver

The structure of the sparse matrix is the same in all iterations. It is built once together with a list that contains the position of each element matrix entry in the sparse matrix. Every further assembly is just an addition along this list. The matrix of the free unknowns is extracted in the same way.

The linear system is solved with UMFPACK. The symbolic factorization is reused, the numerical one is repeated in each iteration.

### 3.7 Equilibrium

`equilibrium!` solves the same equations with $\Delta t=\infty$, so that all storage terms vanish. The loads are raised in several steps. Afterwards, the displacements are set to zero in the results, whereas stresses, pressure and temperature are kept.

### 3.8 Results

Displacement, temperature and pressure are known at the nodes. Stresses, plastic strains and fluxes are known at the integration points. They are projected to the nodes in the least squares sense, with the mass matrix $\int\mathbf{N}^T\mathbf{N}\,dV$. This smooths, and it can overshoot at jumps. For stresses, the mean value of each element is therefore available as well (`:σ_avg`).

## 4. Verification

The following is checked automatically by `test/runtests.jl`:

- the element matrix against differences of the residual, for saturated, unsaturated and plastic states
- exact solutions: patch tests for five combinations of orders, hydrostatic pressure, consolidation (Terzaghi), steady state of a heated column
- results of [OpenGeoSys](https://www.opengeosys.org) (OGS) 6.5.5

Largest differences to OGS on identical meshes:

| | plastic beam | repository, up to 1500 years | repository, up to 1 million years |
|:--|:--|:--|:--|
| displacement | 2e-13 m | 1.5e-11 m | 6e-8 m |
| temperature | | 3e-9 K | 3e-6 K |
| pressure | | 2e-4 Pa | 0.05 Pa |
| stress | | 3e-4 Pa | 0.4 Pa |

The beam is a cantilever of 232,056 linear triangles with a prescribed displacement (`test/ogs/example2.jl`). Both codes take almost the same path to the solution:

![Newton convergence of SFEM and OGS](assets/convergence.png)

The repository is a heat generating waste repository in a geological cross section (`test/ogs/example1.jl`, 8,560 quadratic triangles, 117 time steps). It remains saturated. A variant with desaturation agrees with OGS as well (relative difference of the pressure below 2e-8), if the diffusion of vapour is switched off there.

![Temperature and pore pressure around the repository after 600 years](assets/repository.png)

## 5. Performance

Time for the beam without the linear solver, because the two codes use different ones (UMFPACK and Eigen SparseLU):

![Computing times of SFEM and OGS](assets/benchmark.png)

- With one thread, SFEM assembles 9 times as fast as OGS for the plastic material and 3.5 times as fast for the elastic one. For the repository, it is about 3 times.
- OGS is much more general. In the plastic case, it calls the material library MFront for each integration point.
- In the complete computation, SFEM spends 70 to 80 % of the time in the linear solver. This is where the largest gain is still possible.

These are measurements on one computer (Apple M5) with one build of OGS without OpenMP, not a general ranking.

## 6. Limits

- two dimensions, plane strain, triangles
- one material law: von Mises without hardening, or linear elastic
- fixed time steps
- direct solver on one computer
- no vapour, constant gas pressure, constant viscosity
- the state variables of all time steps are kept in memory
