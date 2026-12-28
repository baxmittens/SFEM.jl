module Domains

using Base.Threads
using SparseArrays
using StaticArrays
using LinearAlgebra
using Printf
import ..MeshReader: GmshMesh
import ..Elements: GenericRefElement, EvaluatedShapeFunctions, saveHistory!, Tri, elMass, elPost, elPostT, elPostH, updateTrialStates!, initStates!, 
	σ_avg, σ_eq_avg, S_avg, initStress!, RefEl, flatten_tuple, _NIPs, elFM, elFT, elSystem, ndofsNode, coupledPairs
import ..IntegrationRules: gaussSimplex
import ...SFEM: Process, LinearElasticity, HeatConduction, HydraulicFlow

include("./Domains/malloc.jl")

mutable struct ProcessDomain{P,T1,T2,ESF1,ESF2,DMD1}
	mma::ProcessDomainMalloc
	nodes::Matrix{Float64}
	connectivity::Vector{Vector{Int64}}
	refel::GenericRefElement
	refel_neumann::GenericRefElement
	els::Vector{T1}
	nnodes::Int
	nels::Int
	dofmap::Matrix{Int}
	shapeFuns::ESF1
	MMat::SparseArrays.UMFPACK.UmfpackLU{Float64, Int64}
	postdata::PostData
	els_neumann::Vector{T2}
	shapeFuns_neumann::ESF2
	fun_neumann::Union{Nothing,Function}
	function ProcessDomain(::Type{P}, nodes, connectivity, els::Vector{T1}, dofmap, nts, ::Type{Val{DOFMAPDIM1}}, 
		::Type{T2}=Nothing; els_neumann::Vector{T2}=Vector{Nothing}(), fun_neumann::Union{Nothing,Function}=nothing,) where {P<:Process,T1,T2,DOFMAPDIM1}
		nips = _NIPs(els[1])
		refel = RefEl(T1)
		refel_neumann = RefEl(T2)
		nels = length(els)
		nnodes = size(nodes,1)
		shapeFuns = EvaluatedShapeFunctions(refel, gaussSimplex, nips)
		ESF1 = typeof(shapeFuns)
		if !isnothing(els_neumann) && length(els_neumann) > 0
			nips_neumann = _NIPs(els_neumann[1])
			shapeFuns_neumann = EvaluatedShapeFunctions(refel_neumann, gaussSimplex, nips_neumann)
			ESF2 = typeof(shapeFuns_neumann)
			ennodes_neumann = length(els_neumann[1].inds)*DOFMAPDIM1
			nels_neumann = length(els_neumann)
		else
			shapeFuns_neumann = nothing
			ESF2 = Nothing
			ennodes_neumann = 1
			nels_neumann = 0
		end
		mma = ProcessDomainMalloc(nels, Val{length(els[1].inds)}, nnodes, nels_neumann, Val{ennodes_neumann}) 
		@threads for i in 1:nels
			el = els[i]
			mma.elMMats[i] = elMass(el, shapeFuns)
		end
		MMat = lu(assembleMass!(mma.Im, mma.Jm, mma.Vm, els, mma.elMMats, nnodes))
		return new{P,T1,T2,ESF1,ESF2,DOFMAPDIM1}(mma, nodes, connectivity, refel, refel_neumann, els, nnodes, nels, dofmap, shapeFuns, MMat, PostData(P, nnodes, nts, nels), els_neumann, shapeFuns_neumann, fun_neumann)
	end
end

"""
    Domain(processes::Tuple, timesteps; dirichletM, dirichletT, dirichletH, initialH, initialT, initialσ, maxiter=10)

Several coupled processes on nested meshes, e.g. `(mechanics,)`, `(mechanics, heat)` or `(mechanics, heat, hydraulics)`.
- `dirichletM/T/H(ΔU, U, nodes, dofmap, actt)`: sets the increments `ΔU` of the prescribed dofs and returns their indices
- `initialH(x)`, `initialT(x)`: initial pore pressure and temperature. The initial temperature causes no stresses.
- `initialσ(x)`: initial effective stress (σ11, σ22, σ33, σ12)
- `maxiter`: maximum number of Newton iterations per step
"""
mutable struct Domain{T}
	processes::T
	mma::DomainMalloc
	ndofs::Int
	nels::Int
	cmap::Vector{Int}
	ucmap::Vector{Int}
	timesteps::Vector{Float64}
	actt::Int
	prevt::Int # history entry of the last converged step, 0 = no history
	Δt::Float64
	λ::Float64 # factor for the body forces
	λ_neumann::Float64 # factor for the Neumann conditions
	dirichletM::Union{Nothing,Function}
	dirichletT::Union{Nothing,Function}
	dirichletH::Union{Nothing,Function}
	initialH::Union{Nothing,Function}
	initialT::Union{Nothing,Function}
	initialσ::Union{Nothing,Function}
	maxiter::Int
	function Domain(processes::T, timesteps::Vector{Float64}; dirichletM = nothing, dirichletT = nothing, dirichletH = nothing, 
		initialH = nothing, initialT = nothing, initialσ = nothing, maxiter::Int = 10) where {T}
		
		@assert all(map(x->length(x.els), processes) .== length(processes[1].els))
		Ps = map(processType, processes)
		@assert allunique(Ps) "each process can only be used once"

		nels = processes[1].nels
		ndofs = sum(map(p->length(p.dofmap), processes))
		ranges = elementRanges(processes)
		pairs = coupledPairs(Ps)
		eldofs = Matrix{Int}(undef, last(last(ranges)), nels)
		for (pdom,range) in zip(processes,ranges), i in 1:nels
			eldofs[range,i] .= vec(pdom.dofmap[:,pdom.els[i].inds])
		end
		mma = DomainMalloc(length(processes), ndofs, eldofs, sum(((i,j),)->length(ranges[i])*length(ranges[j]), pairs))
		buildIJ!(mma, pairs, ranges)

		return new{T}(processes, mma, ndofs, nels, Int[], Int[], timesteps, 0, 0, 1.0, 1.0, 1.0, dirichletM, dirichletT, dirichletH, initialH, initialT, initialσ, maxiter)
	end
end

processType(::ProcessDomain{P}) where {P} = P
processTypes(pdoms::Tuple) = Tuple{map(processType, pdoms)...}

# Position of each process in the element dofs
function elementRanges(processes)
	ns = map(p->size(p.dofmap,1)*length(p.els[1].inds), processes)
	ends = cumsum(collect(ns))
	return [e-n+1:e for (n,e) in zip(ns,ends)]
end

include("./Domains/assembler.jl")

dirichlet(dom::Domain, ::Type{LinearElasticity}) = dom.dirichletM
dirichlet(dom::Domain, ::Type{HeatConduction}) = dom.dirichletT
dirichlet(dom::Domain, ::Type{HydraulicFlow}) = dom.dirichletH

function setBC!(dom::Domain, pdom::ProcessDomain{P}, actt::Int) where {P}
	fun = dirichlet(dom, P)
	return isnothing(fun) ? Int[] : fun(dom.mma.ΔU, dom.mma.U, pdom.nodes, pdom.dofmap, actt)
end

function setBCandCMap!(dom::Domain, pdom::ProcessDomain, actt::Int)
	inds = setBC!(dom, pdom, actt > 0 ? actt : 1)
	append!(dom.cmap, inds)
	return nothing
end

function setBC!(dom::Domain)
	foreach(pdom->setBC!(dom, pdom, dom.actt), dom.processes)
	return nothing
end

function setBCandUCMaps!(dom::Domain)
	empty!(dom.ucmap)
	empty!(dom.cmap)
	foreach(pdom->setBCandCMap!(dom, pdom, dom.actt), dom.processes)
	unique!(dom.cmap) # corner nodes belong to several boundaries
	append!(dom.ucmap, setdiff(1:dom.ndofs, dom.cmap))
	resize!(dom.mma.Ftmp, length(dom.ucmap))
	empty!(dom.mma.luKglob) # belongs to the previous ucmap
	empty!(dom.mma.Ksub)
	return nothing
end

elFNeumann(::Type{LinearElasticity}, args...) = elFM(args...)
elFNeumann(::Type{P}, args...) where {P<:Process} = elFT(args...) # scalar unknown

function integrate_neumann!(pdom::ProcessDomain{P}, actt) where {P}
	elFn = pdom.mma.elFn
	@threads for i in eachindex(pdom.els_neumann)
		el = pdom.els_neumann[i]
    	elFn[i] = elFNeumann(P, pdom.fun_neumann, el, pdom.shapeFuns_neumann, actt)
	end
end

store!(V, k, ::Tuple{}) = k
function store!(V, k, Ks::Tuple)
	K = first(Ks)
	@inbounds for a in 1:length(K)
		V[k+a] = K[a]
	end
	return store!(V, k+length(K), Base.tail(Ks))
end

storeForces!(elF, elFref, e, p, k, ::Tuple{}) = nothing
function storeForces!(elF, elFref, e, p, k, Rs::Tuple)
	Rint,Rext = first(Rs)
	@inbounds for a in 1:length(Rint)
		elF[k+a,e] = Rext[a] - Rint[a]
	end
	@inbounds elFref[p,e] = sum(abs2, Rint) + sum(abs2, Rext)
	return storeForces!(elF, elFref, e, p+1, k+length(Rint), Base.tail(Rs))
end

stepParameters(dom::Domain) = (actt=dom.actt, prevt=dom.prevt, Δt=dom.Δt, λ=dom.λ)

# Element matrices and forces of all processes for the current iterate
integrate!(dom::Domain) = integrate!(processTypes(dom.processes), dom.processes, dom.mma, stepParameters(dom))
function integrate!(::Type{Ps}, pdoms, mma, step) where {Ps<:Tuple}
	shapeFuns = map(p->p.shapeFuns, pdoms)
	dofmaps = map(p->p.dofmap, pdoms)
	@threads for e in eachindex(pdoms[1].els)
		els = map(p->p.els[e], pdoms)
		Ks,Rs = elSystem(Ps, els, shapeFuns, dofmaps, mma.U, mma.Uprev, mma.Uref, step)
		store!(mma.V, (e-1)*mma.nnz_el, Ks)
		storeForces!(mma.elF, mma.elFref, e, 1, 0, Rs)
	end
	foreach(pdom->integrate_neumann!(pdom, step.actt), pdoms)
	return nothing
end

function assembleSystem!(dom::Domain)
	t1 = time()
	integrate!(dom)
	t2 = time()
	println("Integrating element matrices took $(round(t2-t1,digits=8)) seconds")
	assemble!(dom)
	t3 = time()
	println("Assembling blfs and lfs took $(round(t3-t2,digits=8)) seconds")
	return nothing
end

function solveSystem!(dom::Domain)
	ucmap,cmap = dom.ucmap, dom.cmap
	t1 = time()
	Kglob = first(dom.mma.Kglob)
	F,ΔU,U,Ftmp = dom.mma.F,dom.mma.ΔU,dom.mma.U,dom.mma.Ftmp
	Ksub = dom.mma.Ksub
	if isempty(Ksub)
		push!(Ksub, subMatrix(Kglob, ucmap, ucmap), subMatrix(Kglob, ucmap, cmap))
	else
		foreach(sub->update!(sub, Kglob), Ksub)
	end
	Klgobuc, Kglobc = Ksub[1].K, Ksub[2].K
	mul!(Ftmp, Kglobc, ΔU[cmap])
	Ftmp .= F[ucmap] .- Ftmp
	
	if isempty(dom.mma.luKglob)
		luKglob = lu(Klgobuc)
		push!(dom.mma.luKglob, luKglob)
	else
		luKglob = first(dom.mma.luKglob)
		lu!(luKglob, Klgobuc)
	end
	ΔU[ucmap] .= luKglob \ Ftmp
	
	println("Solving the linear system took $(round(time()-t1,digits=8)) seconds")
	U .+= ΔU
	return nothing
end

# Not used anymore: newtonraphson! calls assembleSystem! and solveSystem! directly
function solve!(dom::Domain)
	assembleSystem!(dom)
	solveSystem!(dom)
	return nothing
end

# Out-of-balance forces at the free dofs relative to the size of the element forces for the last
# assembled state. Forces, heat and fluid flows have different units, so each process is measured on its
# own and the largest value is returned.
function relativeResidual(dom::Domain)
	F = dom.mma.F
	isfree = trues(dom.ndofs)
	isfree[dom.cmap] .= false
	relres = 0.0
	for (i,pdom) in enumerate(dom.processes)
		res = sqrt(sum(dof->isfree[dof] ? F[dof]^2 : 0.0, pdom.dofmap))
		ref = sqrt(sum(view(dom.mma.elFref,i,:)))
		if res > 0.0 || isnan(res)
			relres = max(relres, res/ref)
		end
	end
	return relres
end

# Is the last increment of a process negligible?
isNegligible(::Type{P}, normdU, normU) where {P<:Process} = normdU <= 1e-8
isNegligible(::Type{HydraulicFlow}, normdU, normU) = normdU <= max(1e-6, 1e-10*normU) # Pa
function isNegligible(dom::Domain)
	U,ΔU = dom.mma.U,dom.mma.ΔU
	return all(pdom->isNegligible(processType(pdom), norm(view(ΔU,pdom.dofmap)), norm(view(U,pdom.dofmap))), dom.processes)
end

updateTrialStates!(dom::Domain) = updateTrialStates!(processTypes(dom.processes), dom.processes, dom.mma, stepParameters(dom))
function updateTrialStates!(::Type{Ps}, pdoms, mma::DomainMalloc, step) where {Ps<:Tuple}
	shapeFuns = map(p->p.shapeFuns, pdoms)
	dofmaps = map(p->p.dofmap, pdoms)
	@threads for e in eachindex(pdoms[1].els)
		els = map(p->p.els[e], pdoms)
		updateTrialStates!(Ps, els, shapeFuns, dofmaps, mma.U, mma.Uprev, mma.Uref, step)
	end
	return nothing
end

function initStates!(pdom::ProcessDomain{P,T}) where {P,T}
	for el in pdom.els
		initStates!(P, el)
	end
	return nothing
end

function initStates!(dom::Domain)
	for pdom in dom.processes
		initStates!(pdom)
	end
	return nothing
end

# [fun(el) for el in els] with threads. All results must have the same type.
function mapElements(fun::F, els::Vector{<:Tri}) where {F}
	res = Vector{typeof(fun(els[1]))}(undef, length(els))
	@threads for i in eachindex(els)
		res[i] = fun(els[i])
	end
	return res
end

function postSolve!(pdom::ProcessDomain{LinearElasticity, T}, U, Uref, actt) where {T}
	elPosts = mapElements(el->elPost(el, pdom.shapeFuns, actt), pdom.els)
	assemblePost!(pdom.mma.σ, pdom.mma.σ_eq, pdom.mma.εpl, pdom.els, elPosts, pdom.nnodes)
	pdom.postdata.timesteps[actt].pdat[:U] .= transpose(U[pdom.dofmap] .- Uref[pdom.dofmap])
	ldiv!(pdom.postdata.timesteps[actt].pdat[:σ], pdom.MMat, pdom.mma.σ)
	ldiv!(pdom.postdata.timesteps[actt].pdat[:σ_eq], pdom.MMat, pdom.mma.σ_eq)
	ldiv!(pdom.postdata.timesteps[actt].pdat[:εpl], pdom.MMat, pdom.mma.εpl)
	σ_avg_mat = pdom.postdata.timesteps[actt].pdat[:σ_avg]
	σ_eq_avg_mat = pdom.postdata.timesteps[actt].pdat[:σ_eq_avg]
	@threads for i in 1:pdom.nels
		el = pdom.els[i]
		σ_avg_mat[i,:] .= σ_avg(el, actt)
		σ_eq_avg_mat[i,:] .= σ_eq_avg(el, actt)
	end
	return nothing
end
function postSolve!(pdom::ProcessDomain{HeatConduction, T}, U, Uref, actt) where {T}
	elPosts = mapElements(el->elPostT(el, pdom.shapeFuns, actt), pdom.els)
	assemblePostT!(pdom.mma.q, pdom.els, elPosts, pdom.nnodes)
	pdom.postdata.timesteps[actt].pdat[:ΔT] .= transpose(U[pdom.dofmap])
	ldiv!(pdom.postdata.timesteps[actt].pdat[:q], pdom.MMat, pdom.mma.q)
	return nothing
end

function postSolve!(pdom::ProcessDomain{HydraulicFlow, T}, U, Uref, actt) where {T}
	elPosts = mapElements(el->elPostH(el, pdom.shapeFuns, actt), pdom.els)
	assemblePostT!(pdom.mma.q, pdom.els, elPosts, pdom.nnodes)
	pdom.postdata.timesteps[actt].pdat[:p] .= transpose(U[pdom.dofmap])
	ldiv!(pdom.postdata.timesteps[actt].pdat[:qH], pdom.MMat, pdom.mma.q)
	pdom.postdata.timesteps[actt].pdat[:S_avg] .= S_avg.(pdom.els, actt)
	return nothing
end

function postSolve!(dom::Domain)
	foreach(pdom->postSolve!(pdom, dom.mma.U, dom.mma.Uref, dom.actt), dom.processes)
	return nothing
end

# Each element has its own state variables, thus the elements are independent of each other
function saveHistory!(els::Vector{<:Tri}, actt::Int)
	@threads for el in els
		saveHistory!(el, actt)
	end
	return nothing
end
function saveHistory!(dom::Domain)
	updateTrialStates!(dom)
	saveHistory!(dom.processes[1].els, dom.actt)
	return nothing
end

function init_loadstep!(dom::Domain)
	fill!(dom.mma.ΔU, 0.0)
	fill!(dom.mma.F, 0.0)
	setBC!(dom)
	return nothing
end

function newtonraphson!(dom::Domain)
	init_loadstep!(dom)
	numit = 0
	converged = false
	str = "\nconvergence history"
	@info "Start Newton-Raphson iteration"
	while numit < dom.maxiter
		assembleSystem!(dom)
		# The first iteration applies the Dirichlet values and always has to be solved. After that, the
		# residual shows convergence without another factorization. It cannot get small relative to the
		# element forces if these vanish (e.g. free thermal expansion), then the increment decides.
		if numit > 0
			relres = relativeResidual(dom)
			str *= @sprintf(", residual = %.4e", relres)
			converged = relres <= 1e-10
			converged && break
		end
		@info "Newton-Raphson iteration $(numit+1)"
		solveSystem!(dom)
		strnormdU = @sprintf("%.4e", norm(dom.mma.ΔU)) 
		converged = isNegligible(dom)
		fill!(dom.mma.ΔU,0.0)
		str *= "\nstep $(numit+1): normdU = $strnormdU"
		numit += 1
		converged && break
	end
	println(str)
	println()
	converged || @warn "Newton-Raphson did not converge in $numit iterations"
	return converged
end

# Solve one step and store it as step dom.actt. Without convergence, nothing is stored (the plastic strains would be
# wrong for all following steps), the solution goes back to the last converged step and the result is false.
function solveStep!(dom::Domain)
	t1 = time()
	converged = newtonraphson!(dom)
	if !converged
		dom.mma.U .= dom.mma.Uprev
		return false
	end
	@info "Save history variables"
	@time saveHistory!(dom)
	dom.mma.Uprev .= dom.mma.U
	t2 = time()
	@info "Analysis time $(@sprintf("%.2f", t2-t1)) seconds"
	return true
end

function postprocess!(dom::Domain)
	@info "Postprocessing"
	@time postSolve!(dom)
	println()
	return nothing
end

initial(dom::Domain, ::Type{LinearElasticity}) = nothing
initial(dom::Domain, ::Type{HeatConduction}) = dom.initialT
initial(dom::Domain, ::Type{HydraulicFlow}) = dom.initialH

# Start from u = 0, ΔT = initialT(x), p = initialH(x) without any history. The displacements in the results are relative
# to mma.Uref, and the temperature and the pressure in mma.Uref cause no stresses. Here, these are the initial values. 
# If initialσ is given, the initial effective stress is known and the pressure acts completely.
function initialState!(dom::Domain)
	mma = dom.mma
	fill!(mma.U, 0.0)
	for pdom in dom.processes
		fun = initial(dom, processType(pdom))
		if !isnothing(fun)
			mma.U[pdom.dofmap] .= transpose(map(fun, eachrow(pdom.nodes)))
		end
	end
	mma.Uprev .= mma.U
	mma.Uref .= mma.U
	empty!(mma.Ueq)
	initStates!(dom)
	if !isnothing(dom.initialσ)
		fillReference!(dom, HydraulicFlow, 0.0)
		pdom = dom.processes[1]
		foreach(el->initStress!(el, pdom.shapeFuns, dom.initialσ), pdom.els)
	end
	return nothing
end

function fillReference!(dom::Domain, ::Type{P}, val) where {P<:Process}
	for pdom in dom.processes
		if processType(pdom) === P
			dom.mma.Uref[pdom.dofmap] .= val
		end
	end
	return nothing
end

function setStep!(dom::Domain; actt, prevt, Δt, λ=1.0, λ_neumann=1.0)
	dom.actt, dom.prevt, dom.Δt, dom.λ, dom.λ_neumann = actt, prevt, Δt, λ, λ_neumann
	return nothing
end

"""
    equilibrium!(dom; nsteps=10, ramp_neumann=true, Δt=Inf, reset_displacements=true)

Find the state which is in equilibrium with all loads and boundary conditions at the first time `dom.timesteps[1]`.
[`tsolve!`](@ref) then starts from this state and continues with the second time step.

All conditions are frozen at the first time (`actt = 1`). The right hand side (body forces and Neumann conditions)
is raised from 0 to its full value in `nsteps` pseudo time steps, the Dirichlet values apply from the beginning.
- `ramp_neumann`: `false` = the Neumann conditions also apply completely from the beginning
- `Δt`: size of the pseudo time steps. `Inf` = no storage terms, i.e. steady heat and fluid flow. This requires a
  Dirichlet condition for each process, a finite `Δt` does not.
- `reset_displacements`: displacements in the results are relative to the equilibrium. Stresses always are total values.

`initialH` is only the starting point of the iteration here. Pore pressures cause stresses from `p = 0` on, temperatures
from `initialT` on.
"""
function equilibrium!(dom::Domain; nsteps::Int=10, ramp_neumann::Bool=true, Δt::Float64=Inf, reset_displacements::Bool=true)
	mma = dom.mma
	dom.actt = 0
	initialState!(dom)
	fillReference!(dom, HydraulicFlow, 0.0)
	setBCandUCMaps!(dom)
	if isinf(Δt)
		for pdom in dom.processes
			if isdisjoint(pdom.dofmap, dom.cmap)
				error("No Dirichlet condition for $(nameof(processType(pdom))), its steady state is not unique. Use equilibrium!(dom, Δt=...) with a finite Δt.")
			end
		end
	end
	for i in 1:nsteps
		λ = i/nsteps
		@info "equilibrium step $i of $nsteps, load factor $λ"
		setStep!(dom, actt=1, prevt=i > 1 ? 1 : 0, Δt=Δt, λ=λ, λ_neumann=ramp_neumann ? λ : 1.0)
		if !solveStep!(dom)
			error("No equilibrium found for load factor $λ. Try more steps, equilibrium!(dom, nsteps=$(2*nsteps)).")
		end
	end
	if reset_displacements
		for pdom in dom.processes
			if processType(pdom) === LinearElasticity
				mma.Uref[pdom.dofmap] .= mma.U[pdom.dofmap]
			end
		end
	end
	append!(mma.Ueq, mma.U)
	postprocess!(dom)
	return nothing
end

"""
    tsolve!(dom)

Solve all time steps. After [`equilibrium!`](@ref), the first time step is already known.
Stops with an error if a step does not converge. The results of the steps before remain available in `dom`.
"""
function tsolve!(dom::Domain)
	mma = dom.mma
	first_step = isempty(mma.Ueq) ? 1 : 2
	if first_step == 1
		initialState!(dom)
	else
		mma.U .= mma.Ueq
		mma.Uprev .= mma.Ueq
	end
	dom.actt = 0
	setBCandUCMaps!(dom)
	for i in first_step:length(dom.timesteps)
		t = dom.timesteps[i]
		@info "newtonraphson solve t=$t"
		setStep!(dom, actt=i, prevt=i-1, Δt=i > 1 ? t-dom.timesteps[i-1] : 1.0)
		if !solveStep!(dom)
			empty!(mma.Kglob)
			empty!(mma.luKglob)
			empty!(mma.Ksub)
			error("No convergence in step $i of $(length(dom.timesteps)) (t=$t). This step was not stored, the results up to step $(i-1) are available. Try smaller steps.")
		end
		postprocess!(dom)
	end
	empty!(mma.Kglob)
	empty!(mma.luKglob)
	empty!(mma.Ksub)
	return nothing
end

end #module Domains
