include("common/patchtest.jl")

plotting = true

### Meshes for mechanics and temperature. They must be nested!
meshM = GmshMesh(modelpath("patchtest_tri10.msh"))
meshT = GmshMesh(modelpath("patchtest_tri3.msh"))

### Time steps
ts = collect(0.0:1e5:1e5)
nts = length(ts)

### Material
matpars = MatPars(7000.0, 450.0, 1e-5, 1e-5, 1e-5, 50.0, 50.0, 0.0, 2.1e11, 0.3, Inf, 0)

### Loads
# Heat source
bodyforceT(x, matpars, actt) = actt > 1 ? 100.0 : 0.0
# Traction at the right end
fun_neumann_M(x, actt) = actt > 1 ? SVector{2,Float64}(1000.0,0.0) : SVector{2,Float64}(0.0,0.0)

### Processes
states = createStates(meshM, nts)
linelasticity = createProcess(LinearElasticity, meshM, states, matpars, nts, boundary="right", fun_neumann=fun_neumann_M)
heatconduction = createProcess(HeatConduction, meshT, states, matpars, nts, dofoffset=ndofs(linelasticity))
dom = Domain((linelasticity,heatconduction), ts, dirichletM=patchtestDirichletM(meshM), dirichletT=noDirichlet)

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showPatchtest(dom)
end
