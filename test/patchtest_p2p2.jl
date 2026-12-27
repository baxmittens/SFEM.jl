include("common/patchtest.jl")

plotting = true

### Mesh
mesh = GmshMesh(modelpath("patchtest_tri6.msh"))

### Time steps
ts = collect(0.0:1.0:2.0)
nts = length(ts)

### Material
matpars = MatPars(7000.0, 450.0, 1e-5, 1e-5, 1e-5, 50.0, 50.0, 0.0, 2.1e9, 0.3, Inf, 0)

### Loads
# Heat source
bodyforceT(x, matpars, actt) = actt > 1 ? 10.0 : 0.0
# Traction at the right end
fun_neumann_M(x, actt) = actt > 1 ? SVector{2,Float64}(100000.0,0.0) : SVector{2,Float64}(0.0,0.0)

### Processes
states = createStates(mesh, nts)
linelasticity = createProcess(LinearElasticity, mesh, states, matpars, nts, boundary="right", fun_neumann=fun_neumann_M)
heatconduction = createProcess(HeatConduction, mesh, states, matpars, nts, dofoffset=ndofs(linelasticity))
dom = Domain((linelasticity,heatconduction), ts, dirichletM=patchtestDirichletM(mesh), dirichletT=noDirichlet)

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showPatchtest(dom)
end
