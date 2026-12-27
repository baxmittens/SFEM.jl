# SFEM.jl
Statically typed and sized finite element implementation

Implemented is a thermo-mechanically coupled elastoplastic model for triangles up to order 3. The time discretization is backwards Euler, and the solution scheme is a standard Newton-Raphson method.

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
- `test/common/beam.jl`, `benvasim.jl`, `patchtest.jl`: material and boundary conditions of each group of examples
- `src/Setup.jl`: elements, dofmaps and processes from a mesh (`createStates`, `createProcess`)
- `src/Plotting.jl`: `plotResults`

Boundary conditions act on named boundaries of the mesh. Define them in the `.geo` file, e.g. `Physical Curve("right", 102) = {2};`, and select them with `createProcess(..., boundary="right", fun_neumann=f)` for Neumann and `nodesAt(mesh, "right")` for Dirichlet conditions. Several boundaries are selected with `["right", "top"]`. Meshes need the format MSH 4.1. If numbers are given explicitly for the curves, the numbers of the surfaces (materials) remain unchanged.

## Output
<img width="1539" height="839" alt="image" src="https://github.com/user-attachments/assets/b0090a34-c5b2-4af1-ad20-494bf5e183dd" />
