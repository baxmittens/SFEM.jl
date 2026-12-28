# TODO

## Next

- [ ] **Material law as its own type.** Elasticity and von Mises are fixed in the element routines at the moment. A new law should be one type and one function that returns stress, state and tangent. To be decided: the interface, and whether different laws can be used in one mesh.
- [ ] **Drucker-Prager** as the second law, with OGS/MFront as reference. `test/Drucker_Prager.jl` uses von Mises, despite its name.

## Computing time and memory

- [ ] **Exchangeable linear solver.** The solver takes 70 to 80 % of the time of large computations. `test/ogs/benchmark/pardiso.jl` contains a version with PARDISO.
- [ ] **Number of BLAS threads.** `example1.jl` is faster with 4 than with 6 or 8 threads. With one BLAS thread, the assembly on 4 threads is faster too. Run `test/ogs/benchmark/benchmark.jl` on a computer with more cores first, then decide on a limit.
- [ ] **Keep only the last state** of each integration point. The states of all time steps are stored at the moment.

## Physics

- [ ] **Realistic drifts for the desaturation.** Material 12 in `example1.jl` is a region about 3000 m wide. The position of the drifts is missing.
- [ ] **Diffusion of vapour**, needed for hot and unsaturated backfill.
- [ ] **Time step control.** After a step without convergence, the computation has to be restarted with smaller steps by hand.

## Tests and cleaning up

- [ ] **Desaturation of a complete model** in `runtests.jl`. Only the element matrix is tested at the moment.
- [ ] **`Pkg.test`.** The tests are started directly, because DensePolynomials is not registered. VTUFileHandler would have to be added as a test dependency.
- [ ] **Sign of `:q`.** It is stored as `λ∇T`, opposite to the heat flow, while `:qH` has the direction of the water flow.
- [ ] **Unused functions**, marked with `Not used anymore` in `src`: keep or remove.
- [ ] **Publish the documentation**, e.g. with GitHub Pages.
