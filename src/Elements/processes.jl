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
iscoupled(::Type{HeatConduction}, ::Type{HydraulicFlow}) = true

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
const NOFIELDS = (ε=zero(SVector{3,Float64}), ε_prev=zero(SVector{3,Float64}), ΔT=0.0, ΔT_prev=0.0, ΔT_ref=0.0, p=0.0, p_prev=0.0, p_ref=0.0)

@inline function ipFields(::Type{LinearElasticity}, el::E, vals, i) where {E<:Tri}
	𝐁 = Blin0(E, vals.grad𝐍s[i])
	return (𝐁=𝐁, 𝐍u=vals.𝐍s[i], ε=𝐁*vals.u, ε_prev=𝐁*vals.u_prev)
end
@inline function ipFields(::Type{HeatConduction}, el, vals, i)
	𝐍,grad𝐍 = vals.𝐍s[i],vals.grad𝐍s[i]
	return (𝐍T=𝐍, grad𝐍T=grad𝐍, ΔT=dot(𝐍,vals.u), ΔT_prev=dot(𝐍,vals.u_prev), ΔT_ref=dot(𝐍,vals.u_ref), gradT=transpose(grad𝐍)*vals.u)
end
@inline function ipFields(::Type{HydraulicFlow}, el, vals, i)
	𝐍,grad𝐍 = vals.𝐍s[i],vals.grad𝐍s[i]
	return (𝐍p=𝐍, grad𝐍p=grad𝐍, p=dot(𝐍,vals.u), p_prev=dot(𝐍,vals.u_prev), p_ref=dot(𝐍,vals.u_ref), gradp=transpose(grad𝐍)*vals.u)
end

# Quantities which are needed by several contributions and thus computed once: stress and material tangent, flux of the
# fluid and its derivatives. The state of the fluid (fluidState) is already contained in ip.
@inline material(::Type{P}, ip) where {P<:Process} = NamedTuple()
@inline function material(::Type{LinearElasticity}, ip)
	ΔT = ip.ΔT-ip.ΔT_ref
	return (σ=response(ip.matpars, ip.ε, ip.εpl, ΔT, ip.σ0)[1], ℂ=materialTangent(ip.matpars, ip.ε, ip.εpl, ΔT, ip.σ0))
end
# Flux qH = -kr*𝐤*(∇p - ϱ_w*r*g). qH_p and qH_T are the derivatives for constant ∇p
@inline function material(::Type{HydraulicFlow}, ip)
	𝐤 = hydraulic_conductivity(Val{2}, ip.matpars)
	𝐤g = 𝐤*fluidGravity(ip)
	𝐤grad = 𝐤*ip.gradp - ip.r*𝐤g
	return (𝐤r=ip.kr*𝐤, qH=-ip.kr*𝐤grad, qH_p=ip.kr*ip.r_p*𝐤g-ip.kr_p*𝐤grad, qH_T=ip.kr*ip.r_T*𝐤g)
end

# The type assertions of the loads (::Float64 etc.) are important: loads are defined in the examples. If they use a global
# variable which is not const, their type is unknown, which would slow down everything that is computed with them.

### Residuals: internal and external part, R = internal - external. ip.λ scales the body forces.

@inline function ipForces(::Type{LinearElasticity}, ip)
	σ = ip.σ - ip.matpars.α_B*ip.p_s*𝐦 # total stress
	b = ip.λ*density(ip)*bodyforceM(ip.x, ip.matpars, ip.actt)::SVector{2,Float64}
	return transpose(ip.𝐁)*σ*ip.dV, transpose(NMat(ip.𝐍u))*b*ip.dV
end
@inline function ipForces(::Type{HeatConduction}, ip)
	mp = ip.matpars
	𝐤 = thermal_conductivity(Val{2}, mp) - dryConductivity(ip)*𝐈
	Rint = (heatCapacity(ip)*(ip.ΔT-ip.ΔT_prev)/ip.Δt + advection(ip))*ip.𝐍T + ip.grad𝐍T*(𝐤*ip.gradT)
	return Rint*ip.dV, ip.𝐍T*(ip.λ*bodyforceT(ip.x, mp, ip.actt)::Float64*ip.dV)
end
# Mass balance of the fluid divided by the constant ϱ_w, the density of the fluid is ϱ_w*r
@inline function ipForces(::Type{HydraulicFlow}, ip)
	mp = ip.matpars
	Rint = (storage(ip)/ip.Δt)*ip.𝐍p + ip.grad𝐍p*(ip.r*(ip.𝐤r*ip.gradp))
	Rext = ip.𝐍p*(ip.λ*bodyforceH(ip.x, mp, ip.actt)::Float64) + ip.grad𝐍p*(ip.r^2*(ip.𝐤r*fluidGravity(ip)))
	return Rint*ip.dV, Rext*ip.dV
end
@inline fluidGravity(ip) = ip.λ*ip.matpars.ϱ_w*gravityH(ip.x, ip.matpars, ip.actt)::SVector{2,Float64}

const 𝐈 = one(SMatrix{2,2,Float64,4})

# Heat transported by the flowing fluid, 0 without HydraulicFlow
@inline advection(ip) = haskey(ip, :qH) ? ip.matpars.c_w*ip.matpars.ϱ_w*ip.r*dot(ip.qH,ip.gradT) : 0.0

# Change of the fluid mass per volume in the current step divided by ϱ_w. The parts: volumetric strain, compression of 
# fluid and grains, change of the saturation, thermal expansion
@inline storage(ip) = storageParts(ip)[1]
@inline function storageParts(ip)
	(; S,S_p,r,r_p,r_T,p) = ip
	mp = ip.matpars
	Δε,Δp,ΔT = dot(𝐦,ip.ε-ip.ε_prev), p-ip.p_prev, ip.ΔT-ip.ΔT_prev
	ΔS = S - saturation(mp, ip.p_prev).S
	φ_S = mp.φ + p*S*mp.S
	A = S*mp.α_B*Δε + S^2*mp.S*Δp + φ_S*ΔS - S*mp.β*ΔT # multiplied by r
	B = mp.φ*(mp.β_wp*Δp - mp.β_wT*ΔT) # multiplied by S, does not depend on r
	A_p = S_p*mp.α_B*Δε + 2*S*S_p*mp.S*Δp + S^2*mp.S + (S+p*S_p)*mp.S*ΔS + φ_S*S_p - S_p*mp.β*ΔT
	st = r*A + S*B
	st_p = r_p*A + r*A_p + S_p*B + S*mp.φ*mp.β_wp
	st_T = r_T*A - r*S*mp.β - S*mp.φ*mp.β_wT
	return st, st_p, st_T
end

### Blocks of the element matrix

@inline ipBlock(::Type{LinearElasticity}, ::Type{LinearElasticity}, ip) = transpose(ip.𝐁)*((ip.dV*ip.ℂ)*ip.𝐁)
# Derivative of the self-weight with respect to p or T, x_r and x_S are the derivatives of r and S
@inline function weightBlock(ip, S_x, r_x, 𝐍)
	ϱ_x = ip.matpars.φ*ip.matpars.ϱ_w*(S_x*ip.r + ip.S*r_x)
	return (transpose(NMat(ip.𝐍u))*bodyforceM(ip.x, ip.matpars, ip.actt)::SVector{2,Float64})*transpose(𝐍)*(ip.λ*ϱ_x*ip.dV)
end
@inline function ipBlock(::Type{LinearElasticity}, ::Type{HeatConduction}, ip)
	dσdT = grad(x->response(ip.matpars, ip.ε, ip.εpl, x, ip.σ0), ip.ΔT-ip.ΔT_ref)
	return transpose(ip.𝐁)*dσdT*transpose(ip.𝐍T)*ip.dV - weightBlock(ip, 0.0, ip.r_T, ip.𝐍T)
end
@inline function ipBlock(::Type{LinearElasticity}, ::Type{HydraulicFlow}, ip)
	return -(transpose(ip.𝐁)*𝐦)*transpose(ip.𝐍p)*(ip.matpars.α_B*ip.p_s_p*ip.dV) - weightBlock(ip, ip.S_p, ip.r_p, ip.𝐍p)
end

@inline function ipBlock(::Type{HeatConduction}, ::Type{HeatConduction}, ip)
	mp = ip.matpars
	𝐤 = thermal_conductivity(Val{2}, mp) - dryConductivity(ip)*𝐈
	c = (heatCapacity(ip) + mp.φ*mp.ϱ_w*mp.c_w*ip.S*ip.r_T*(ip.ΔT-ip.ΔT_prev))/ip.Δt
	K = ip.grad𝐍T*(ip.dV*𝐤)*transpose(ip.grad𝐍T) + ((c*ip.dV)*ip.𝐍T)*transpose(ip.𝐍T)
	haskey(ip, :qH) || return K
	a = mp.c_w*mp.ϱ_w*ip.dV
	return K + ip.𝐍T*transpose(ip.grad𝐍T*ip.qH)*(a*ip.r) + ip.𝐍T*transpose(ip.𝐍T)*(a*dot(ip.r_T*ip.qH+ip.r*ip.qH_T, ip.gradT))
end
@inline function ipBlock(::Type{HeatConduction}, ::Type{HydraulicFlow}, ip)
	mp = ip.matpars
	a = mp.c_w*mp.ϱ_w
	c = mp.φ*a*(ip.S_p*ip.r+ip.S*ip.r_p)*(ip.ΔT-ip.ΔT_prev)/ip.Δt + a*dot(ip.r_p*ip.qH+ip.r*ip.qH_p, ip.gradT)
	𝐊 = ip.𝐍T*transpose(ip.𝐍p)*c - ip.𝐍T*transpose(ip.grad𝐍p*(ip.𝐤r*ip.gradT))*(a*ip.r)
	return (𝐊 + (ip.grad𝐍T*ip.gradT)*transpose(ip.𝐍p)*(mp.φ*mp.λ_w*ip.S_p))*ip.dV
end

@inline function ipBlock(::Type{HydraulicFlow}, ::Type{HydraulicFlow}, ip)
	𝐊 = ip.grad𝐍p*(ip.r*ip.𝐤r)*transpose(ip.grad𝐍p) - (ip.grad𝐍p*(ip.r_p*ip.qH+ip.r*ip.qH_p))*transpose(ip.𝐍p)
	return 𝐊*ip.dV + ip.𝐍p*transpose(ip.𝐍p)*(storageParts(ip)[2]/ip.Δt*ip.dV)
end
@inline ipBlock(::Type{HydraulicFlow}, ::Type{LinearElasticity}, ip) = ip.𝐍p*transpose(transpose(ip.𝐁)*𝐦)*(ip.r*ip.S*ip.matpars.α_B/ip.Δt*ip.dV)
@inline function ipBlock(::Type{HydraulicFlow}, ::Type{HeatConduction}, ip)
	𝐊 = -(ip.grad𝐍p*(ip.r_T*ip.qH+ip.r*ip.qH_T))*transpose(ip.𝐍T)
	return 𝐊*ip.dV + ip.𝐍p*transpose(ip.𝐍T)*(storageParts(ip)[3]/ip.Δt*ip.dV)
end

### Results at the integration point for the converged solution

@inline function updateTrialStates!(::Type{LinearElasticity}, state::IPStateVars2D, ip)
	ΔT = ip.ΔT-ip.ΔT_ref
	state.σtr,state.εpltr = response(ip.matpars, ip.ε, ip.εpl, ΔT, ip.σ0)
	state.σ_eq_tr = σ_eq(ip.matpars, ip.ε, state.εpltr, ΔT, ip.σ0)
	return nothing
end
@inline function updateTrialStates!(::Type{HeatConduction}, state::IPStateVars2D, ip)
	state.qtr = (thermal_conductivity(Val{2}, ip.matpars) - dryConductivity(ip)*𝐈)*ip.gradT
	return nothing
end
@inline function updateTrialStates!(::Type{HydraulicFlow}, state::IPStateVars2D, ip)
	state.qHtr = material(HydraulicFlow, ip).qH
	state.Str = ip.S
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
		ip = merge(NOFIELDS, $(fields...), (matpars=el.matpars, εpl=εpl, σ0=state.σ0, x=el.nodes*vals[1].𝐍s[i], dV=vals[1].detJs[i]*shapeFuns[1].wips[i], 
			actt=step.actt, Δt=step.Δt, λ=step.λ))
		return merge(ip, fluidState(ip))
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
