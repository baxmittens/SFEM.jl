# Tests and comparisons

## Automatic tests

```
julia -t 4 test/runtests.jl
```

takes about half a minute and checks

- von Mises plasticity: Hooke's law, return to the yield surface, consistent tangent
- the element matrix of the coupled element against differences of the residual, saturated and unsaturated
- examples with exact solutions: patch tests, hydrostatic pressure, consolidation (Terzaghi), steady state of a heated column
- stored results of OpenGeoSys (`test/reference`): the plastic beam on a coarse mesh and the first 20 years of the repository. The latter needs VTUFileHandler and is skipped without it
- the behaviour if a step does not converge

The tests run the examples as they are. `runExample("file.jl", variable=value)` in `runtests.jl` replaces the assignment of single variables, e.g. the mesh.

Unsaturated flow is only tested for the element matrix. Plots and computing times are not tested.

## Examples

`p2p1` means quadratic shape functions for the displacements and linear ones for temperature and pressure.

| file in `test` | content |
|:--|:--|
| `patchtest_*.jl` | constant stress and temperature, exact for every element |
| `beam_*.jl` | plastic cantilever with thermal load |
| `Drucker_Prager.jl` | fixed square with thermal stresses (von Mises, despite the name) |
| `benvasim_*.jl` | heat generating repository |
| `hydrostatic_p1.jl` | pore water at rest |
| `terzaghi_p2p1.jl` | consolidation, compared with the exact solution |
| `heated_column_p2p1p1.jl` | all three processes |

## Comparison with OpenGeoSys

The results are summarized in the [white paper](whitepaper.md#4.-Verification).

| file in `test/ogs` | content |
|:--|:--|
| `example1.jl` | repository in a geological cross section, up to 1 million years. `desaturation = true` lowers the pressure to -32 MPa in one region |
| `example1_compare.jl` | writes both results and their differences to VTU files |
| `example1_profile.jl` | profile of the first time steps |
| `example2.jl` | plastic beam with 232,056 triangles |
| `benchmark/benchmark.jl` | speed, scaling with the number of threads and Newton convergence of both examples |

The benchmark also runs on computers without a graphics card and does not need VTUFileHandler (Julia 1.11 or newer). PARDISO needs an x86 processor.

```
cd test/ogs/benchmark
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. benchmark.jl --quick
julia --project=. benchmark.jl
```

The options, e.g. for a comparison with OGS, are described at the beginning of the file.

The other files read meshes with [VTUFileHandler.jl](https://github.com/baxmittens/VTUFileHandler.jl), results of OGS with [XDMFFileHandler.jl](https://github.com/baxmittens/XDMFFileHandler.jl). Both have to be installed separately. The results of OGS are not part of the repository.
