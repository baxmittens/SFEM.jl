# Elastoplastic cantilever 10 x 1 on the mesh of the OGS project Example2/run/Balken.prj (SMALL_DEFORMATION):
# 232056 Tri3 elements, left end clamped, right end displaced by -0.3 in 10 steps.
# Same problem as beam_fine_p1p1.jl, but with the mesh and the yield stress of OGS.
include("../common/beam.jl")
include("../common/vtu.jl")

plotting = true

### Mesh
mesh = vtuMesh(joinpath(@__DIR__, "Example2", "run", "beam.vtu"), boundaries=Dict("left"=>(x->abs(x[1]) < 1e-9), "right"=>(x->abs(x[1]-10.0) < 1e-9)))

### Time steps
ts = collect(0.0:0.1:1.0)
nts = length(ts)

### Material. OGS uses the MFront law DruckerPrager with FrictionParameter 0, i.e. von Mises with sqrt(J2) <= Cohesion
# and thus the yield stress sqrt(3)*Cohesion
σy = sqrt(3)*2e8
matpars = MatPars(7000.0, 450.0, 1e-5, 1e-5, 1e-5, 50.0, 50.0, 0.0, 2.1e11, 0.3, σy, 0)

### Boundary conditions
dirichletBeam = beamDirichletM(mesh, ts, -0.3, fixed_x=false)

### Processes
states = createStates(mesh, nts)
linelasticity = createProcess(LinearElasticity, mesh, states, matpars, nts)
dom = Domain((linelasticity,), ts, dirichletM=dirichletBeam)

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showBeam(dom)
end
