# SFEM.jl

A compact finite element code in Julia for thermo-hydro-mechanical problems in porous media.

![Temperature and pore pressure around a repository after 600 years](assets/repository.png)

*Heat generating repository in a geological cross section. The heat raises the temperature and, because the water expands more than the pores, also the pore pressure.*

## What it computes

- **Mechanics:** linear elastic or von Mises plastic, plane strain
- **Heat:** conduction, and advection with the pore water
- **Water:** Darcy flow, saturated or unsaturated (Richards), with variable density
- each process alone or in any combination, solved together with Newton's method

Elements are triangles with 3, 6 or 10 nodes.

## Where to start

| you want to | read |
|:--|:--|
| understand the model and the code | [White paper](whitepaper.md) |
| set up a computation | [Guide](guide.md) |
| know how the results are checked | [Tests and comparisons](tests.md) |
| look up a function | [Reference](api.md) |

## Installation

```
git clone https://github.com/baxmittens/SFEM.jl.git
cd SFEM.jl/test
julia -t auto
```

In Julia:

```
include("install.jl") # takes some minutes
include("beam_medium_p3p1.jl")
```
