# Unit square with a completely fixed boundary, heated from the boundary. The thermal stresses cause plastic strains.
include("common/common.jl")

plotting = true

### Mesh
mesh = GmshMesh(modelpath("patchtest_fine_tri6.msh"))

### Time steps
ts = collect(0.0:1e4:10e4)
nts = length(ts)

### Material (von Mises plasticity)
matpars = MatPars(7000.0, 450.0, 1e-5, 1e-5, 1e-5, 50.0, 50.0, 0.0, 2.1e11, 0.3, 2e8, 0)

### Boundary conditions
boundaryNodes(nodes) = unique(vcat(nodesAt(nodes, 1, 0.0), nodesAt(nodes, 1, 1.0), nodesAt(nodes, 2, 0.0), nodesAt(nodes, 2, 1.0)))
dirichletM(ΔU, U, nodes, dofmap, actt) = vec(dofmap[:,boundaryNodes(nodes)])
function dirichletT(ΔU, U, nodes, dofmap, actt)
	inds = dofmap[1,boundaryNodes(nodes)]
	if actt > 1
		ΔU[inds] .= 1000.0 .- U[inds]
	end
	return inds
end

### Processes
states = createStates(mesh, nts)
linelasticity = createProcess(LinearElasticity, mesh, states, matpars, nts)
heatconduction = createProcess(HeatConduction, mesh, states, matpars, nts, dofoffset=ndofs(linelasticity))
dom = Domain((linelasticity,heatconduction), ts, dirichletM=dirichletM, dirichletT=dirichletT)

### Solve
@time tsolve!(dom)

### Plot
if plotting
	f = showResults(dom, xStart=SVector{2,Float64}(0.5,0.0), xEnd=SVector{2,Float64}(0.5,1.0), nsamplepoints=40, 
		valkeys_dom=[[:U, :σ, :εpl, :σ_eq],[:ΔT, :q]])
end
