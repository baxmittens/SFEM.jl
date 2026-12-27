# Only fluid flow: the equilibrium with gravity is the hydrostatic pressure, afterwards the top is flooded
include("common/column.jl")

plotting = true

### Mesh
mesh = GmshMesh(modelpath("patchtest_tri3.msh"))

### Time steps
ts = collect(0.0:2e3:2e4)
nts = length(ts)

### Boundary condition: the pressure at the top rises from 0 to 5000 Pa in the second time step
inds_top = nodesAt(mesh, "top")
function floodedTop(ΔU, U, nodes, dofmap, actt)
	dofs = dofmap[1,inds_top]
	ΔU[dofs] .= (actt > 1 ? 5000.0 : 0.0) .- U[dofs]
	return dofs
end

### Processes
states = createStates(mesh, nts)
hydraulics = createProcess(HydraulicFlow, mesh, states, matpars, nts)
dom = Domain((hydraulics,), ts, dirichletH=floodedTop)

### Solve
@time equilibrium!(dom, nsteps=1)
@time tsolve!(dom)

p_eq = hydraulics.postdata.timesteps[1].pdat[:p]
println("Largest deviation from the hydrostatic pressure: ", maximum(abs, p_eq .- map(hydrostatic, eachrow(mesh.nodes))), " Pa")

### Plot
if plotting
	f = showColumn(dom, valkeys_line=[:p_1, :qH_2], valkeys_dom=[[:p, :qH]])
end
