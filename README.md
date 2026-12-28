# SFEM.jl

A compact finite element code in Julia for thermo-hydro-mechanical problems in porous media, with statically sized elements.

![Temperature and pore pressure around a repository after 600 years](docs/src/assets/repository.png)

*Heat generating repository in a geological cross section (`test/ogs/example1.jl`)*

## Features

- **Mechanics:** linear elastic or von Mises plastic, plane strain
- **Heat:** conduction, and advection with the pore water
- **Water:** Darcy flow, saturated or unsaturated (Richards, van Genuchten), variable density, Biot coupling
- **Coupling:** each process alone or in any combination, solved together with Newton's method
- **Elements:** triangles with 3, 6 or 10 nodes, the order can differ between the processes
- **Equilibrium:** initial state under gravity in a separate phase
- **Plots:** interactive, with GLMakie

The aim is a simple code that is fast nevertheless. It has about 2,000 lines without plotting and relies on [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl): all matrices of an element have a fixed size that is known to the compiler.

## Installation

In the terminal:

```
git clone https://github.com/baxmittens/SFEM.jl.git
cd SFEM.jl/test
julia -t auto
```

In Julia:

```julia
include("install.jl") # takes some minutes
include("beam_medium_p3p1.jl")
```

<img width="1539" height="839" alt="Plastic beam in the interactive plot" src="https://github.com/user-attachments/assets/b0090a34-c5b2-4af1-ad20-494bf5e183dd" />

## A computation in short

```julia
states    = createStates(meshM, nts)
mechanics = createProcess(LinearElasticity, meshM, states, matpars, nts)
heat      = createProcess(HeatConduction, meshT, states, matpars, nts, dofoffset=ndofs(mechanics))
dom       = Domain((mechanics, heat), ts, dirichletM=supports, dirichletT=temperature)
tsolve!(dom)
```

The [guide](docs/src/guide.md) contains the complete example. More examples are in `test`.

## Documentation

| | |
|:--|:--|
| [White paper](docs/src/whitepaper.md) | the physics, and how they are implemented |
| [Guide](docs/src/guide.md) | meshes, boundary conditions, loads, results |
| [Tests and comparisons](docs/src/tests.md) | what is checked, list of the examples |
| [TODO](TODO.md) | open points |

The pages can be read here or built as a website with a reference of all functions (Julia 1.11 or newer). The start page is then `docs/build/index.html`.

```
julia --project=docs docs/make.jl
```

## Verification and speed

The results agree with exact solutions and with [OpenGeoSys](https://www.opengeosys.org) (OGS) 6.5.5. For a plastic beam with 232,056 elements, the displacements differ by 2e-13 m at most. On one thread, and without the linear solver, SFEM needs 8.4 s for this computation and OGS 68 s. The [white paper](docs/src/whitepaper.md#4-verification) contains the details and the limits of this comparison.

The automatic tests take about half a minute:

```
julia -t 4 test/runtests.jl
```

## Limits

Two dimensions, plane strain, triangles, one plastic material law without hardening, fixed time steps, direct solver, no water vapour.

## License

See [LICENSE](LICENSE).
