# SFEM.jl
Statically typed and sized finite element implementation

Implemented is a thermo-hydro-mechanically coupled elastoplastic model for triangles up to order 3. The pore space is fully saturated or partially saturated according to the Richards assumption (Darcy flow, Biot coupling). Mechanics, heat conduction and fluid flow can be used alone or in any combination. The time discretization is backwards Euler, and the solution scheme is a standard Newton-Raphson method.

The objective was to write a relatively simple standard finite element discretization with emphasis on computing speed, which is realized by heavily relying on [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl). The src-folder contains just under 2000 lines of code.

```
github.com/AlDanial/cloc v 2.06  T=0.02 s (815.8 files/s, 116283.3 lines/s)
-------------------------------------------------------------------------------
Language                     files          blank        comment           code
-------------------------------------------------------------------------------
Julia                           15            165             36           1937
-------------------------------------------------------------------------------
SUM:                            15            165             36           1937
-------------------------------------------------------------------------------
``` 

## Installation

In the terminal
```
git clone https://github.com/baxmittens/SFEM.jl.git
cd SFEM.jl/test
julia -t auto
```

In Julia
```
include("install.jl") # takes some minutes
include("beam_medium_p3p1.jl")
```

## Examples

The examples in `test` only contain what distinguishes them: mesh, time steps, loads and processes. `p2p1` means quadratic shape functions for the displacements and linear ones for the temperature. Set `plotting = false` to skip the plot.

- `test/common/common.jl`: imports and helpers for all examples
- `test/common/beam.jl`, `benvasim.jl`, `patchtest.jl`, `column.jl`: material and boundary conditions of each group of examples
- `src/Setup.jl`: elements, dofmaps and processes from a mesh (`createStates`, `createProcess`)
- `src/Plotting.jl`: `plotResults`. The switch `minus equilibrium` (keyword `difference=true`) shows all results minus those of the first time step, i.e. the changes since `equilibrium!`

Boundary conditions act on named boundaries of the mesh. Define them in the `.geo` file, e.g. `Physical Curve("right", 102) = {2};`, and select them with `createProcess(..., boundary="right", fun_neumann=f)` for Neumann and `nodesAt(mesh, "right")` for Dirichlet conditions. Several boundaries are selected with `["right", "top"]`. Meshes need the format MSH 4.1. If numbers are given explicitly for the curves, the numbers of the surfaces (materials) remain unchanged.

## Tests

```
julia -t 4 test/runtests.jl
```

runs all automatic tests in about half a minute:

- von Mises plasticity: Hooke's law, return to the yield surface, consistent tangent
- element matrix of the coupled THM element against differences of the residual, saturated and unsaturated
- examples with exact solutions: patch tests, hydrostatic pressure, consolidation (Terzaghi), steady state of the heated column
- comparison with stored results of OGS (`test/reference`): plastic beam on the coarse mesh and the first 20 years of `test/ogs/example1.jl`. The latter needs VTUFileHandler and is skipped without it
- error handling if a step does not converge

The examples are used as they are. `runExample("file.jl", variable=value)` in `runtests.jl` replaces the assignment of single variables, e.g. the mesh.

## Hydraulics

`HydraulicFlow` computes the absolute pore pressure `p` (positive in compression) and the flux `qH = -k_H*(∇p - ϱ_w*g)`. The material parameters are keywords of `MatPars`: `k_Hx`, `k_Hy` (permeability / viscosity), `S` (storage coefficient), `α_B` (Biot coefficient), `β` (thermal expansion of the water relative to the pores) and `ϱ_w`. In coupled computations, `σ` is the effective stress; the total stress is `σ - α_B*p` in the normal components (`σ - α_B*(p - p0)` without `equilibrium!`, see below). The displacements should have a higher order than the pressure, e.g. `p2p1`.

Loads are functions like for the other processes: `bodyforceH` (fluid source) and `gravityH` (gravity of the fluid). The gravity of the medium is part of `bodyforceM`. For Neumann conditions, inflow is positive.

### Unsaturated flow, variable density and advection

All of this is off by default. `porousMedium(...)` creates the `MatPars` from the properties of solid (`_s`) and water (`_w`):

```julia
matpars = porousMedium(ϱ_s=2685.0, c_s=576.5, λ_s=2.45, α_T=7e-6, E=6e9, ν=0.3, φ=0.245, k=1.19e-19, α_B=0.6, # solid, φ: porosity, k: permeability [m²]
	ϱ_w=1095.0, c_w=4200.0, λ_w=0.6, μ=0.0012,                 # water
	β_wp=3.2e-10, β_wT=5e-4, p_w0=7.5e6, T_w0=298.15,          # ϱ = ϱ_w*(1 + β_wp*(p-p_w0) - β_wT*(T-T_w0))
	vG_m=0.4, vG_p=42e6, χ_S=1.0)                              # van Genuchten and Bishop
```

- Richards: the pressure of the gas is constant, `p < 0` is suction. `vG_m > 0` switches on van Genuchten for the saturation, `S_e = (1 + (-p/vG_p)^n)^(-m)` with `n = 1/(1-m)`, and Mualem for the relative permeability. `S_res`, `S_max` and `kr_min` are the limits. The saturation is stored for each element as `:S_avg`.
- The pressure `χ*p` acts on the solid, with Bishop's parameter `χ = S^χ_S`. For `χ_S=Inf`, suction does not act on the mechanics.
- `c_w > 0` adds the heat transported by the flowing water.
- `T` is `ΔT` in the results. With `initialT`, it can be an absolute temperature, which then has to be used in `T_w0` and in the boundary conditions as well.
- Diffusion of vapour is not contained.

## Computations in two phases

```julia
equilibrium!(dom, nsteps=10) # state at ts[1]
tsolve!(dom)                 # continues with ts[2]
```

`equilibrium!` freezes all boundary conditions at the first time and raises the right hand side (body forces and Neumann conditions) in `nsteps` pseudo time steps. Heat and fluid flow are steady in this phase. The result is the first time step, and `tsolve!` starts from it with all stresses, plastic strains, pressures and temperatures. An initial pressure distribution is not required.

- `ramp_neumann=false`: the Neumann conditions apply completely from the beginning, only the body forces are raised
- `Δt=1e10`: finite pseudo time steps, necessary if a process has no Dirichlet condition
- `reset_displacements=false`: the displacements in the results include those of the equilibrium phase

### Initial pressure without `equilibrium!`

`Domain(..., initialH=x->...)` sets an initial pressure `p0`. If `tsolve!` is called directly, the computation starts with zero displacements and stresses. The full pressure would then act as a sudden load in the first step, and the medium would swell although nothing has happened. Therefore, only the change `p - p0` acts on the mechanics, just as only `ΔT` causes thermal stresses. The flow always uses the absolute pressure.

| | only `tsolve!` | `equilibrium!`, then `tsolve!` |
|---|---|---|
| pressure acting on the mechanics | `p - p0` | `p` |
| total stress (normal components) | `σ - α_B*(p - p0)` | `σ - α_B*p` |
| initial effective stress | 0 | from body forces, loads and pore pressure |
| `initialH` | initial and reference pressure (0 if not given) | only the starting point of the iteration, usually not needed |

Without `equilibrium!`, all stresses are changes relative to the initial state. This is sufficient for elastic problems in which only these changes matter. Use `equilibrium!` with self-weight (`bodyforceM`), which would otherwise act suddenly in the first step, and with plasticity, because yielding depends on the actual stresses.

Examples: `hydrostatic_p1.jl` (hydraulics), `terzaghi_p2p1.jl` (with mechanics), `heated_column_p2p1p1.jl` (all processes).

### Known initial stress and temperature

`Domain(..., initialσ=x->SVector(σ11,σ22,σ33,σ12))` prescribes the initial effective stress. The complete pressure `p` then acts on the mechanics also without `equilibrium!`, i.e. the total stress is `σ - α_B*χ*p`. If this state is not in equilibrium with the loads, the first step contains the resulting displacements. `initialT` is the initial temperature, only changes relative to it cause stresses.

With `equilibrium!`, `initialσ` is the stress from which the equilibrium is computed. It applies completely from the beginning, thus use `nsteps=1` for elastic materials (see `test/ogs/example1.jl`).

## Comparison with OpenGeoSys

`test/ogs/example1.jl` computes a repository in a geological cross section (8560 Tri6 elements, equilibrium and 117 time steps up to 1 million years) with the meshes, materials and time steps of the OGS project `test/ogs/Example1/run/00_test_THM.prj` (process THERMO_RICHARDS_MECHANICS). With `desaturation = true`, the pressure in the region of material 12 is lowered to -32 MPa in the first 10 years (`desat.prj`), which tests the unsaturated flow. The meshes are read from VTU files with [VTUFileHandler.jl](https://github.com/baxmittens/VTUFileHandler.jl), which has to be installed. Results of OGS (`out`, `out_full`) are not part of the repository.

## Steps without convergence

If the Newton iteration of a step does not converge within 10 iterations (`Domain(..., maxiter=10)`), `tsolve!` stops with an error. The step is not stored, because its plastic strains would be wrong for all following steps. The results of all steps before remain available in `dom` and can be plotted. Usually, smaller steps help.

## Output
<img width="1539" height="839" alt="image" src="https://github.com/user-attachments/assets/b0090a34-c5b2-4af1-ad20-494bf5e183dd" />
