# Contributions of the processes and of their couplings to the element system.
#
# The element dofs are ordered process by process. Each pair of processes (P1,P2) has a block dR_P1/dU_P2 of the
# element matrix. A new process needs
#   ndofsNode(P), elVals(P, ...), ipFields(P, ...): dofs per node, nodal values and fields at an integration point
#   ipBlock(P, P, ip), ipForces(P, ip)            : tangent and residual
#   updateTrialStates!(P, state, ip)              : results at the integration point
# and for each coupling iscoupled(P1, P2) = true and ipBlock(P1, P2, ip).

# Degrees of freedom per node
ndofsNode(::Type{LinearElasticity}) = 2
ndofsNode(::Type{HeatConduction}) = 1
ndofsNode(::Type{HydraulicFlow}) = 1

# Does the residual of P1 depend on the unknowns of P2? Only these blocks are computed and stored.
iscoupled(::Type{P1}, ::Type{P2}) where {P1<:Process,P2<:Process} = P1 === P2
iscoupled(::Type{LinearElasticity}, ::Type{HeatConduction}) = true
iscoupled(::Type{LinearElasticity}, ::Type{HydraulicFlow}) = true
iscoupled(::Type{HydraulicFlow}, ::Type{LinearElasticity}) = true
iscoupled(::Type{HydraulicFlow}, ::Type{HeatConduction}) = true

# Coupled pairs (i,j) in the order in which the blocks are stored
coupledPairs(Ps) = [(i,j) for j in eachindex(Ps) for i in eachindex(Ps) if iscoupled(Ps[i],Ps[j])]

const 𝐦 = SVector{3,Float64}(1.0,1.0,0.0) # volumetric strain = 𝐦ᵀε

### Nodal values and derivatives of the shape functions of one process in one element

nodalDofs(::Type{LinearElasticity}, dofmap, inds) = dofmap[SVector{2,Int}(1,2),inds][:]
nodalDofs(::Type{P}, dofmap, inds) where {P<:Process} = dofmap[1,inds]

# U: current iterate, Uprev: last converged step, Uref: reference state
@inline function elVals(::Type{P}, el::Tri, shapeFuns, dofmap, U, Uprev, Uref) where {P<:Process}
	Js = Jacobis(el.nodes, shapeFuns.d𝐍s)
	detJs = DetJs(Js)
	@assert all(detJs .> 0) "error: det(J) < 0"
	grad𝐍s = Grad𝐍s(shapeFuns.d𝐍s, elInvJs(Js))
	eldofs = nodalDofs(P, dofmap, el.inds)
	return (𝐍s=shapeFuns.𝐍s, grad𝐍s=grad𝐍s, detJs=detJs, u=U[eldofs], u_prev=Uprev[eldofs], u_ref=Uref[eldofs])
end

### Fields at one integration point

# Values of the fields if the corresponding process is not part of the domain
const NOFIELDS = (ε=zero(SVector{3,Float64}), ε_prev=zero(SVector{3,Float64}), ΔT=0.0, ΔT_prev=0.0, p=0.0, p_prev=0.0, p_ref=0.0)

@inline function ipFields(::Type{LinearElasticity}, el::E, vals, i) where {E<:Tri}
	𝐁 = Blin0(E, vals.grad𝐍s[i])
	return (𝐁=𝐁, 𝐍u=vals.𝐍s[i], ε=𝐁*vals.u, ε_prev=𝐁*vals.u_prev)
end
@inline function ipFields(::Type{HeatConduction}, el, vals, i)
	𝐍,grad𝐍 = vals.𝐍s[i],vals.grad𝐍s[i]
	return (𝐍T=𝐍, grad𝐍T=grad𝐍, ΔT=dot(𝐍,vals.u), ΔT_prev=dot(𝐍,vals.u_prev), gradT=transpose(grad𝐍)*vals.u)
end
@inline function ipFields(::Type{HydraulicFlow}, el, vals, i)
	𝐍,grad𝐍 = vals.𝐍s[i],vals.grad𝐍s[i]
	return (𝐍p=𝐍, grad𝐍p=grad𝐍, p=dot(𝐍,vals.u), p_prev=dot(𝐍,vals.u_prev), p_ref=dot(𝐍,vals.u_ref), gradp=transpose(grad𝐍)*vals.u)
end

# Stress and material tangent are needed by several contributions and thus computed once
@inline material(::Type{P}, ip) where {P<:Process} = NamedTuple()
@inline function material(::Type{LinearElasticity}, ip)
	return (σ=response(ip.matpars, ip.ε, ip.εpl, ip.ΔT)[1], ℂ=materialTangent(ip.matpars, ip.ε, ip.εpl, ip.ΔT))
end

### Residuals: internal and external part, R = internal - external. ip.λ scales the body forces.

@inline function ipForces(::Type{LinearElasticity}, ip)
	σ = ip.σ - ip.matpars.α_B*(ip.p-ip.p_ref)*𝐦 # total stress
	b = ip.λ*ip.matpars.ϱ*bodyforceM(ip.x, ip.matpars, ip.actt)
	return transpose(ip.𝐁)*σ*ip.dV, transpose(NMat(ip.𝐍u))*b*ip.dV
end
@inline function ipForces(::Type{HeatConduction}, ip)
	mp = ip.matpars
	𝐤 = thermal_conductivity(Val{2}, mp)
	Rint = (mp.ϱ*mp.c_p*(ip.ΔT-ip.ΔT_prev)/ip.Δt)*ip.𝐍T + ip.grad𝐍T*(𝐤*ip.gradT)
	return Rint*ip.dV, ip.𝐍T*(ip.λ*bodyforceT(ip.x, mp, ip.actt)*ip.dV)
end
@inline function ipForces(::Type{HydraulicFlow}, ip)
	mp = ip.matpars
	𝐤 = hydraulic_conductivity(Val{2}, mp)
	storage = mp.α_B*dot(𝐦,ip.ε-ip.ε_prev) + mp.S*(ip.p-ip.p_prev) - mp.β*(ip.ΔT-ip.ΔT_prev)
	Rint = (storage/ip.Δt)*ip.𝐍p + ip.grad𝐍p*(𝐤*ip.gradp)
	Rext = ip.𝐍p*(ip.λ*bodyforceH(ip.x, mp, ip.actt)) + ip.grad𝐍p*(𝐤*fluidGravity(ip))
	return Rint*ip.dV, Rext*ip.dV
end
@inline fluidGravity(ip) = ip.λ*ip.matpars.ϱ_w*gravityH(ip.x, ip.matpars, ip.actt)

### Blocks of the element matrix

@inline ipBlock(::Type{LinearElasticity}, ::Type{LinearElasticity}, ip) = transpose(ip.𝐁)*ip.ℂ*ip.𝐁*ip.dV
@inline function ipBlock(::Type{LinearElasticity}, ::Type{HeatConduction}, ip)
	dσdT = grad(x->response(ip.matpars, ip.ε, ip.εpl, x), ip.ΔT)
	return transpose(ip.𝐁)*dσdT*transpose(ip.𝐍T)*ip.dV
end
@inline ipBlock(::Type{LinearElasticity}, ::Type{HydraulicFlow}, ip) = -(transpose(ip.𝐁)*𝐦)*transpose(ip.𝐍p)*(ip.matpars.α_B*ip.dV)

@inline function ipBlock(::Type{HeatConduction}, ::Type{HeatConduction}, ip)
	mp = ip.matpars
	𝐤 = thermal_conductivity(Val{2}, mp)
	return ip.grad𝐍T*𝐤*transpose(ip.grad𝐍T)*ip.dV + ip.𝐍T*transpose(ip.𝐍T)*(mp.ϱ*mp.c_p/ip.Δt*ip.dV)
end

@inline function ipBlock(::Type{HydraulicFlow}, ::Type{HydraulicFlow}, ip)
	𝐤 = hydraulic_conductivity(Val{2}, ip.matpars)
	return ip.grad𝐍p*𝐤*transpose(ip.grad𝐍p)*ip.dV + ip.𝐍p*transpose(ip.𝐍p)*(ip.matpars.S/ip.Δt*ip.dV)
end
@inline ipBlock(::Type{HydraulicFlow}, ::Type{LinearElasticity}, ip) = ip.𝐍p*transpose(transpose(ip.𝐁)*𝐦)*(ip.matpars.α_B/ip.Δt*ip.dV)
@inline ipBlock(::Type{HydraulicFlow}, ::Type{HeatConduction}, ip) = ip.𝐍p*transpose(ip.𝐍T)*(-ip.matpars.β/ip.Δt*ip.dV)

### Results at the integration point for the converged solution

@inline function updateTrialStates!(::Type{LinearElasticity}, state::IPStateVars2D, ip)
	state.σtr,state.εpltr = response(ip.matpars, ip.ε, ip.εpl, ip.ΔT)
	state.σ_eq_tr = σ_eq(ip.matpars, ip.ε, state.εpltr, ip.ΔT)
	return nothing
end
@inline function updateTrialStates!(::Type{HeatConduction}, state::IPStateVars2D, ip)
	state.qtr = thermal_conductivity(Val{2}, ip.matpars)*ip.gradT
	return nothing
end
@inline function updateTrialStates!(::Type{HydraulicFlow}, state::IPStateVars2D, ip)
	state.qHtr = -hydraulic_conductivity(Val{2}, ip.matpars)*(ip.gradp - fluidGravity(ip))
	return nothing
end

### Element loop over the integration points. Ps = Tuple{P1,P2,...}, els and vals contain one entry per process.
# step = (actt, prevt, Δt, λ): prevt is the history entry of the last converged step, 0 = no history

@generated function ipFields(::Type{Ps}, els, vals, shapeFuns, step, i) where {Ps<:Tuple}
	P = Ps.parameters
	fields = [:(ipFields($(P[k]), els[$k], vals[$k], i)) for k in eachindex(P)]
	return quote
		Base.@_inline_meta
		el = els[1]
		state = el.state.state[i]
		εpl = step.prevt > 0 ? state.εpl[step.prevt] : zero(SVector{3,Float64})
		return merge(NOFIELDS, $(fields...), (matpars=el.matpars, εpl=εpl, x=el.nodes*vals[1].𝐍s[i], dV=vals[1].detJs[i]*shapeFuns[1].wips[i], 
			actt=step.actt, Δt=step.Δt, λ=step.λ))
	end
end

@generated function ipSystem(::Type{Ps}, ipf) where {Ps<:Tuple}
	P = Ps.parameters
	mats = [:(material($(Pk), ipf)) for Pk in P]
	blocks = [:(ipBlock($(P[i]), $(P[j]), ip)) for (i,j) in coupledPairs(P)]
	forces = [:(ipForces($(Pk), ip)) for Pk in P]
	return quote
		Base.@_inline_meta
		ip = merge(ipf, $(mats...))
		return ($(blocks...),), ($(forces...),)
	end
end

_add(a::Tuple, b::Tuple) = map(_add, a, b)
_add(a, b) = a + b

_NIPs(::Type{Tri{DIM, NNODES, NIPs, DIMtimesNNodes}}) where {DIM, NNODES, NIPs, DIMtimesNNodes} = NIPs

# Blocks of the element matrix (order of coupledPairs) and for each process the internal and external forces
function elSystem(::Type{Ps}, els, shapeFuns, dofmaps, U, Uprev, Uref, step) where {Ps<:Tuple}
	vals = allElVals(Ps, els, shapeFuns, dofmaps, U, Uprev, Uref)
	Ks,Rs = ipSystem(Ps, ipFields(Ps, els, vals, shapeFuns, step, 1))
	for i in 2:_NIPs(typeof(els[1]))
		dKs,dRs = ipSystem(Ps, ipFields(Ps, els, vals, shapeFuns, step, i))
		Ks,Rs = _add(Ks,dKs),_add(Rs,dRs)
	end
	return Ks,Rs
end

@generated function allElVals(::Type{Ps}, els, shapeFuns, dofmaps, U, Uprev, Uref) where {Ps<:Tuple}
	P = Ps.parameters
	return Expr(:tuple, [:(elVals($(P[k]), els[$k], shapeFuns[$k], dofmaps[$k], U, Uprev, Uref)) for k in eachindex(P)]...)
end

@generated function updateTrialStates!(::Type{Ps}, els, shapeFuns, dofmaps, U, Uprev, Uref, step) where {Ps<:Tuple}
	updates = [:(updateTrialStates!($(Pk), els[1].state.state[i], ip)) for Pk in Ps.parameters]
	return quote
		vals = allElVals(Ps, els, shapeFuns, dofmaps, U, Uprev, Uref)
		for i in 1:_NIPs(typeof(els[1]))
			ip = ipFields(Ps, els, vals, shapeFuns, step, i)
			$(updates...)
		end
		return nothing
	end
end

# Results at the integration points times shape functions, for the projection to the nodes
function elPostH(el::Tri, shapeFuns, actt)
	detJs = DetJs(Jacobis(el.nodes, shapeFuns.d𝐍s))
	return sum(ntuple(i->elPost(shapeFuns.𝐍s[i], el.state.state[i].qH[actt], detJs[i], shapeFuns.wips[i]), length(detJs)))
end
