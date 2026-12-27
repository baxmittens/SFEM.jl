# Consolidation (Terzaghi) in two phases: first the equilibrium with gravity, then a load on the top. The load is
# carried by the pore water at first and then slowly by the soil skeleton.
include("common/column.jl")

plotting = true

### Meshes for mechanics and hydraulics. They must be nested!
# The displacements need a higher order than the pressure, equal orders cause oscillations of the pressure.
meshM = GmshMesh(modelpath("patchtest_tri6.msh"))
meshH = GmshMesh(modelpath("patchtest_tri3.msh"))

### Time steps
# The pressure also oscillates if the first step after the load is smaller than about h²/(6c_v)
c_v = k_H/(matpars.S + matpars.α_B^2/E_oed)
ts = vcat(0.0, exp.(range(log(0.005), log(1.0), 40))./c_v)
nts = length(ts)

### Loads
q0 = 1e5
fun_neumann_M(x, actt) = actt > 1 ? SVector{2,Float64}(0.0,-q0) : SVector{2,Float64}(0.0,0.0)

### Processes
states = createStates(meshM, nts)
linelasticity = createProcess(LinearElasticity, meshM, states, matpars, nts, boundary="top", fun_neumann=fun_neumann_M)
hydraulics = createProcess(HydraulicFlow, meshH, states, matpars, nts, dofoffset=ndofs(linelasticity))
dom = Domain((linelasticity,hydraulics), ts, dirichletM=columnDirichletM(meshM), dirichletH=drainedTop(meshH))

### Solve
@time equilibrium!(dom, nsteps=5)
@time tsolve!(dom)

### Comparison with the exact excess pressure
p0 = matpars.α_B*q0/(matpars.α_B^2 + matpars.S*E_oed)
terzaghi(y, t) = p0*sum(4/((2j+1)*π)*sin((2j+1)*π/2*(1-y))*exp(-((2j+1)*π/2)^2*c_v*t) for j in 0:100)
for i in (10,20,30,nts)
	p = hydraulics.postdata.timesteps[i].pdat[:p]
	dev = maximum(x->abs(x[1]-hydrostatic(x[2])-terzaghi(x[2][2],ts[i])), zip(p, eachrow(meshH.nodes)))
	println("t = $(round(ts[i]/86400,digits=1)) days: largest deviation from Terzaghi $(round(100*dev/p0,digits=2)) % of the initial pressure")
end

### Plot
if plotting
	f = showColumn(dom, valkeys_line=[:p_1, :U_2, :σ_2, :qH_2], valkeys_dom=[[:U, :σ],[:p, :qH]])
end
