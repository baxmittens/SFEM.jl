include("common/beam.jl")

plotting = true

### Mesh
mesh = GmshMesh(modelpath("beam_fine_tri3.msh"))

### Time steps
ts = collect(0.0:1e6:10e6)
nts = length(ts)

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
