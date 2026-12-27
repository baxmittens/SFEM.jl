include("common/benvasim.jl")

plotting = true

### Mesh
mesh = GmshMesh(modelpath("benvasim_tri10.msh"))

### Time steps (2000 years)
ts = vcat(0.0,collect(range(1, 63115200000.0, 100)))
nts = length(ts)

### Loads
# Overburden
fun_neumann_M(x, actt) = SVector{2,Float64}(0.0,0.0)

### Processes
states = createStates(mesh, nts)
linelasticity = createProcess(LinearElasticity, mesh, states, matpars, nts, boundary="top", fun_neumann=fun_neumann_M)
heatconduction = createProcess(HeatConduction, mesh, states, matpars, nts, dofoffset=ndofs(linelasticity))
dom = Domain((linelasticity,heatconduction), ts, dirichletM=benvasimDirichletM(mesh), dirichletT=benvasimDirichletT(mesh))

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showBenvasim(dom, valkeys_dom=[[:U, :σ, :σ_avg],[:ΔT, :q]], fieldrows=false)
end
