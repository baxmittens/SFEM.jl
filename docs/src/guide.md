# Guide

## A first computation

A block of clay, 1 m x 1 m, is heated by 50 K at the bottom and kept at its initial temperature at the top. It can slide along its sides and its bottom.

```julia
using StaticArrays
import SFEM: LinearElasticity, HeatConduction
import SFEM.Elements: porousMedium
import SFEM.MeshReader: GmshMesh, cornerMesh
import SFEM.Domains: Domain, tsolve!
import SFEM.Setup: createStates, createProcess, ndofs, nodesAt

# Meshes: quadratic for the displacements, linear for the temperature
meshM = GmshMesh("models/2d/patchtest_tri6.msh")
meshT = cornerMesh(meshM)

# Time steps in seconds
ts = collect(range(0.0, 5e6, 21))
nts = length(ts)

# Material
matpars = porousMedium(ϱ_s=2700.0, c_s=900.0, λ_s=2.0, α_T=1e-5, E=1e9, ν=0.3, φ=0.2,
	k=1e-19, μ=1e-3, α_B=0.8, ϱ_w=1000.0, c_w=4200.0, λ_w=0.6)

# Boundary conditions
bottom, top = nodesAt(meshT, "bottom"), nodesAt(meshT, "top")
function temperature(ΔU, U, nodes, dofmap, actt)
	ΔU[dofmap[1,bottom]] .= (actt > 1 ? 50.0 : 0.0) .- U[dofmap[1,bottom]]
	return vcat(dofmap[1,bottom], dofmap[1,top])
end
sides, base = nodesAt(meshM, ["left", "right"]), nodesAt(meshM, "bottom")
supports(ΔU, U, nodes, dofmap, actt) = vcat(dofmap[1,sides], dofmap[2,base])

# Processes
states = createStates(meshM, nts)
mechanics = createProcess(LinearElasticity, meshM, states, matpars, nts)
heat = createProcess(HeatConduction, meshT, states, matpars, nts, dofoffset=ndofs(mechanics))
dom = Domain((mechanics, heat), ts, dirichletM=supports, dirichletT=temperature)

tsolve!(dom)

# Results of the last time step
T = heat.postdata.timesteps[end].pdat[:ΔT]
u = mechanics.postdata.timesteps[end].pdat[:U]
```

Start Julia with several threads (`julia -t 4`), the elements are then integrated in parallel.

The examples in `test` follow the same pattern. The parts they have in common are in `test/common`. Set `plotting = false` in an example to skip the plot.

## Meshes and boundaries

Meshes come from Gmsh in the format MSH 4.1, with triangles of 3, 6 or 10 nodes. All processes need the same triangles, but their order may differ. The mesh with the highest order belongs into `createStates`.

Boundaries are selected by name. Define them in the `.geo` file:

```
Physical Curve("right", 102) = {2};
```

`"right"` can then be used in `nodesAt` and `createProcess`, and several boundaries with `["right", "top"]`. If the numbers of the curves are given explicitly, the numbers of the surfaces (materials) remain unchanged.

For several materials, pass a `Dict` from the number of the Physical Surface to its parameters.

## Boundary conditions

**Prescribed values (Dirichlet)** are functions `f(ΔU, U, nodes, dofmap, actt)`. They write the missing increment into `ΔU` and return the indices of the prescribed unknowns. `dofmap[i,n]` is the index of component `i` at node `n`, and `actt` is the number of the time step. If nothing is written, the value stays as it is.

**Fluxes and tractions (Neumann)** are functions `f(x, actt)`:

```julia
createProcess(HeatConduction, mesh, states, matpars, nts, boundary="right", fun_neumann=(x, actt)->10.0)
```

Heat and water flowing in are positive. For the mechanics, the result is a traction `SVector(tx, ty)`.

## Loads

Loads in the volume are global functions, which are redefined:

```julia
import SFEM.Elements: bodyforceM, bodyforceT, bodyforceH, gravityH
bodyforceM(x, matpars, actt) = SVector(0.0, -9.81)  # weight of the medium, multiplied by its density
gravityH(x, matpars, actt)   = SVector(0.0, -9.81)  # gravity acting on the pore water
bodyforceT(x, matpars, actt) = 0.0                  # heat source
bodyforceH(x, matpars, actt) = 0.0                  # source of water
```

- They remain valid until the end of the Julia session. `test/common/common.jl` resets them for each example.
- They have to return `Float64`: `0.0` and not `0`.
- Global variables used in them should be `const`, otherwise the assembly becomes slow.

## Water in the pores

`HydraulicFlow` computes the absolute pore pressure, positive in compression. Without further parameters, the pores are saturated and the density is constant. The following is switched on by parameters of `porousMedium` or `MatPars`:

| effect | parameters |
|:--|:--|
| unsaturated flow | `vG_m > 0`, `vG_p`, limits `S_res`, `S_max`, `kr_min` |
| action of suction on the skeleton | `χ_S`, `Inf` switches it off |
| variable density of the water | `β_wp`, `β_wT`, `p_w0`, `T_w0` |
| heat carried by the water | `c_w > 0` |

`T_w0` refers to the same scale as the unknown temperature. This is the change of the temperature by default, and the absolute temperature if `initialT` and the boundary conditions are given that way.

## Computations in two phases

```julia
equilibrium!(dom, nsteps=10) # state at ts[1]
tsolve!(dom)                 # continues with ts[2]
```

`equilibrium!` freezes all boundary conditions at the first time and raises body forces and Neumann conditions in `nsteps` steps. Heat and water flow are steady in this phase. The result is stored as the first time step, and `tsolve!` starts from it with all stresses, plastic strains, pressures and temperatures.

- `ramp_neumann=false`: the Neumann conditions apply completely from the beginning
- `Δt=1e10`: finite pseudo time steps, necessary if a process has no Dirichlet condition
- `reset_displacements=false`: the displacements in the results include those of the equilibrium phase

Use it whenever self-weight acts, and with plasticity, because yielding depends on the actual stresses.

### Without equilibrium

If `tsolve!` is called directly, all stresses are changes relative to the initial state. Only the change of the pressure acts on the mechanics, just as only the change of the temperature does. Otherwise, the initial pressure would act as a sudden load in the first step.

| | only `tsolve!` | `equilibrium!`, then `tsolve!` |
|:--|:--|:--|
| pressure acting on the mechanics | `p - p0` | `p` |
| total stress (normal components) | `σ - α_B*(p - p0)` | `σ - α_B*p` |
| initial effective stress | 0 | from the loads |
| `initialH` | initial pressure `p0` (0 if not given) | only the starting point of the iteration |

The table applies to saturated pores. In unsaturated pores, `χ*p` takes the place of `p`.

### Known initial stress

`Domain(..., initialσ=x->SVector(σ11,σ22,σ33,σ12))` prescribes the initial effective stress. The complete pressure then acts on the mechanics also without `equilibrium!`. If this state is not in equilibrium with the loads, the first step contains the resulting displacements.

With `equilibrium!`, `initialσ` is the stress from which the equilibrium is computed. It applies completely from the beginning, thus use `nsteps=1` for elastic materials.

## Results

`process.postdata.timesteps[i].pdat` contains the results of time step `i`, with one row per node or element:

| process | key | content | per |
|:--|:--|:--|:--|
| mechanics | `:U` | displacement | node |
| | `:σ`, `:σ_avg` | effective stress (11, 22, 12) | node, element |
| | `:εpl` | plastic strain (11, 22, 2·12) | node |
| | `:σ_eq`, `:σ_eq_avg` | deviatoric stress | node, element |
| heat | `:ΔT` | temperature | node |
| | `:q` | `λ∇T`, **opposite** to the direction of the heat flow | node |
| water | `:p` | pore pressure | node |
| | `:qH` | flux of the water, in the direction of the flow | node |
| | `:S_avg` | saturation | element |

`src/Plotting.jl` shows them with GLMakie. It is not part of the module and has to be included:

```julia
include("src/Plotting.jl")
plotResults(dom, xStart=SVector(0.5,0.0), xEnd=SVector(0.5,1.0), valkeys_dom=[[:U, :σ],[:ΔT, :q]])
```

The left side shows fields, the right side shows values along the line from `xStart` to `xEnd`. The switch `minus equilibrium` subtracts the first time step.

## If a step does not converge

`tsolve!` stops with an error. The step is not stored, and the results of all steps before remain available in `dom`. Usually, smaller time steps help. The limit of 10 iterations can be raised with `Domain(..., maxiter=20)`.
