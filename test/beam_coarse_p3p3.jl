include("common/beam.jl")

plotting = true

### Mesh
mesh = GmshMesh(modelpath("beam_grob_tri10.msh"))

### Time steps
ts = collect(0.0:1e4:20e4)
nts = length(ts)

### Boundary conditions
dirichletBeam = beamDirichletM(mesh, ts, -0.1, fixed_x=true)
# Heat flux at the right end
fun_neumann_T(x, actt) = 10000.0

### Processes
states = createStates(mesh, nts)
linelasticity = createProcess(LinearElasticity, mesh, states, matpars, nts)
heatconduction = createProcess(HeatConduction, mesh, states, matpars, nts, dofoffset=ndofs(linelasticity), boundary="right", fun_neumann=fun_neumann_T)
dom = Domain((linelasticity,heatconduction), ts, dirichletM=dirichletBeam, dirichletT=noDirichlet)

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showBeam(dom)
end
