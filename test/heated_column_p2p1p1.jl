# All three processes in two phases: first the equilibrium with gravity, then heating from the bottom. The water 
# expands more than the pores, which raises the pore pressure until the water has drained.
include("common/column.jl")

plotting = true

### Meshes. They must be nested!
meshM = GmshMesh(modelpath("patchtest_tri6.msh"))
meshTH = GmshMesh(modelpath("patchtest_tri3.msh"))

### Time steps
ts = vcat(0.0, exp.(range(log(1e4), log(2e7), 40)))
nts = length(ts)

### Boundary conditions
# Constant temperature at the top, the bottom is heated by 50 K after the equilibrium
inds_top, inds_bottom = nodesAt(meshTH, "top"), nodesAt(meshTH, "bottom")
function heatedBottom(ΔU, U, nodes, dofmap, actt)
	dofs_top, dofs_bottom = dofmap[1,inds_top], dofmap[1,inds_bottom]
	ΔU[dofs_bottom] .= (actt > 1 ? 50.0 : 0.0) .- U[dofs_bottom]
	return vcat(dofs_top, dofs_bottom)
end

### Processes
states = createStates(meshM, nts)
linelasticity = createProcess(LinearElasticity, meshM, states, matpars, nts)
heatconduction = createProcess(HeatConduction, meshTH, states, matpars, nts, dofoffset=ndofs(linelasticity))
hydraulics = createProcess(HydraulicFlow, meshTH, states, matpars, nts, dofoffset=ndofs(linelasticity)+ndofs(heatconduction))
dom = Domain((linelasticity,heatconduction,hydraulics), ts, dirichletM=columnDirichletM(meshM), dirichletT=heatedBottom, dirichletH=drainedTop(meshTH))

### Solve
@time equilibrium!(dom, nsteps=5)
@time tsolve!(dom)

### Plot
if plotting
	f = showColumn(dom, valkeys_line=[:p_1, :ΔT_1, :U_2, :σ_2], valkeys_dom=[[:U, :σ],[:ΔT, :q],[:p, :qH]])
end
