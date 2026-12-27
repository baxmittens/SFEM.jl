include("common/benvasim.jl")

plotting = true

### Meshes for mechanics and temperature. They must be nested!
meshM = GmshMesh(modelpath("benvasim_tri10.msh"))
meshT = GmshMesh(modelpath("benvasim_tri3.msh"))

### Time steps (2000 years)
ts = vcat(0.0,collect(range(1, 63115200000.0, 10)))
nts = length(ts)

### Loads
# Overburden
fun_neumann_M(x, actt) = SVector{2,Float64}(0.0,-14000000.0)

### Processes
states = createStates(meshM, nts)
linelasticity = createProcess(LinearElasticity, meshM, states, matpars, nts, boundary="top", fun_neumann=fun_neumann_M)
heatconduction = createProcess(HeatConduction, meshT, states, matpars, nts, dofoffset=ndofs(linelasticity))
dom = Domain((linelasticity,heatconduction), ts, dirichletM=benvasimDirichletM(meshM), dirichletT=benvasimDirichletT(meshT))

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showBenvasim(dom)
end
