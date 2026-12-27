include("common/beam.jl")

plotting = true

### Meshes for mechanics and temperature. They must be nested!
meshM = GmshMesh(modelpath("beam_medium_tri10.msh"))
meshT = GmshMesh(modelpath("beam_medium_tri3.msh"))

### Time steps
ts = collect(0.0:1e5:5e5)
nts = length(ts)

### Boundary conditions
dirichletBeam = beamDirichletM(meshM, ts, -0.1, fixed_x=true)
# Heat flux at the right end
fun_neumann_T(x, actt) = 10.0

### Processes
states = createStates(meshM, nts)
linelasticity = createProcess(LinearElasticity, meshM, states, matpars, nts)
heatconduction = createProcess(HeatConduction, meshT, states, matpars, nts, dofoffset=ndofs(linelasticity), boundary="right", fun_neumann=fun_neumann_T)
dom = Domain((linelasticity,heatconduction), ts, dirichletM=dirichletBeam, dirichletT=noDirichlet)

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showBeam(dom)
end
