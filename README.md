# SFEM.jl
Statically typed and sized finite element implementation

Implemented is a thermo-hydro-mechanically coupled elastoplastic model for triangles up to order 3. The pore space is fully saturated (Darcy flow, Biot coupling). Mechanics, heat conduction and fluid flow can be used alone or in any combination. The time discretization is backwards Euler, and the solution scheme is a standard Newton-Raphson method.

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
- `src/Plotting.jl`: `plotResults`

Boundary conditions act on named boundaries of the mesh. Define them in the `.geo` file, e.g. `Physical Curve("right", 102) = {2};`, and select them with `createProcess(..., boundary="right", fun_neumann=f)` for Neumann and `nodesAt(mesh, "right")` for Dirichlet conditions. Several boundaries are selected with `["right", "top"]`. Meshes need the format MSH 4.1. If numbers are given explicitly for the curves, the numbers of the surfaces (materials) remain unchanged.

## Hydraulics

`HydraulicFlow` computes the absolute pore pressure `p` (positive in compression) and the flux `qH = -k_H*(∇p - ϱ_w*g)`. The material parameters are keywords of `MatPars`: `k_Hx`, `k_Hy` (permeability / viscosity), `S` (storage coefficient), `α_B` (Biot coefficient), `β` (thermal expansion of the water relative to the pores) and `ϱ_w`. In coupled computations, `σ` is the effective stress; the total stress is `σ - α_B*p` in the normal components (`σ - α_B*(p - p0)` without `equilibrium!`, see below). The displacements should have a higher order than the pressure, e.g. `p2p1`.

Loads are functions like for the other processes: `bodyforceH` (fluid source) and `gravityH` (gravity of the fluid). The gravity of the medium is part of `bodyforceM`. For Neumann conditions, inflow is positive.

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

## Steps without convergence

If the Newton iteration of a step does not converge within 10 iterations, `tsolve!` stops with an error. The step is not stored, because its plastic strains would be wrong for all following steps. The results of all steps before remain available in `dom` and can be plotted. Usually, smaller steps help.

## Output
<img width="1539" height="839" alt="image" src="https://github.com/user-attachments/assets/b0090a34-c5b2-4af1-ad20-494bf5e183dd" />
