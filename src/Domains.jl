module Domains

using Base.Threads
using SparseArrays
using StaticArrays
using LinearAlgebra
using Printf
import ..MeshReader: GmshMesh
import ..Elements: GenericRefElement, GenericElement, EvaluatedShapeFunctions, dim, elStiffness, elStiffnessTM, elStiffnessT, saveHistory!, 
	Tri, Tri3, Tri6, Tri10, elMass, elPost, elPostT, updateTrialStates!, initStates!, σ_avg, σ_eq_avg, RefEl, flatten_tuple, _NIPs, elFM, elFT
import ..IntegrationRules: gaussSimplex
import ...SFEM: Process, LinearElasticity, HeatConduction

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

mutable struct Domain{T}
	processes::T
	mma::DomainMalloc
	ndofs::Int
	nels::Int
	cmap::Vector{Int}
	ucmap::Vector{Int}
	timesteps::Vector{Float64}
	actt::Int
	dirichletM::Union{Nothing,Function}
	dirichletT::Union{Nothing,Function}
	function Domain(processes::T, timesteps::Vector{Float64}; dirichletM = nothing, dirichletT = nothing) where {T}
		
		@assert all(map(x->length(x.els), processes) .== length(processes[1].els))

		ndofs_el = sum(map(p->size(p.dofmap,1)*length(p.els[1].inds), processes))
		nels = processes[1].nels
		ndofs = sum(map(p->size(p.nodes,1) * size(p.dofmap,1), processes))
		mma = DomainMalloc(nels,ndofs,ndofs_el)
		cmap = Vector{Int}()
		ucmap = Vector{Int}()

		return new{T}(processes, mma, ndofs, nels, cmap, ucmap, timesteps, 0, dirichletM, dirichletT)
	end
end

include("./Domains/assembler.jl")

function setBC!(dom::Domain, eladom::ProcessDomain{LinearElasticity,T}, actt::Int) where {T}
	nodes = eladom.nodes
	U = dom.mma.U
	ΔU = dom.mma.ΔU
	dofmap = eladom.dofmap
	return dom.dirichletM(ΔU, U, nodes, dofmap, actt)
end

function setBC!(dom::Domain, eladom::ProcessDomain{HeatConduction,T}, actt::Int) where {T}
	nodes = eladom.nodes
	U = dom.mma.U
	ΔU = dom.mma.ΔU
	dofmap = eladom.dofmap
	return dom.dirichletT(ΔU, U, nodes, dofmap, actt)
end

function setBCandCMap!(dom::Domain, eladom::ProcessDomain{P,T}, actt::Int) where {P,T}
	inds = setBC!(dom, eladom, actt > 0 ? actt : 1)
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
	return nothing
end

function integrate_neumann!(pdom::ProcessDomain{LinearElasticity}, actt)
	elFn = pdom.mma.elFn
	@threads for i in eachindex(pdom.els_neumann)
		el = pdom.els_neumann[i]
    	elFn[i] = elFM(pdom.fun_neumann, el, pdom.shapeFuns_neumann, actt)
	end
end

function integrate_neumann!(pdom::ProcessDomain{HeatConduction}, actt)
	elFn = pdom.mma.elFn
	@threads for i in eachindex(pdom.els_neumann)
		el = pdom.els_neumann[i]
    	elFn[i] = elFT(pdom.fun_neumann, el, pdom.shapeFuns_neumann, actt)
	end
end

function integrateTM!(elMats, els1, els2, dofmap1, dofmap2, shapeFuns1, shapeFuns2, U, Uprev, actt, Δt)
	@threads for i in eachindex(els1)
		el1 = els1[i]
		el2 = els2[i]
    	elMats[i] = elStiffnessTM(el1, el2, dofmap1, dofmap2, U, Uprev, shapeFuns1, shapeFuns2, actt, Δt)
	end
end

function integrateTM!(elMats::Vector{Tuple{SMatrix{N, N, Float64, NN}, SVector{N, Float64}}}, pdoms::Tuple{ProcessDomain{LinearElasticity,T1},ProcessDomain{HeatConduction,T2}}, U, Uprev, actt, Δt) where {N,NN,T1,T2}
	pdom1,pdom2 = pdoms
	els1,els2 = pdom1.els,pdom2.els
	integrateTM!(elMats, els1, els2, pdom1.dofmap, pdom2.dofmap, pdom1.shapeFuns, pdom2.shapeFuns, U, Uprev, actt, Δt)
	integrate_neumann!(pdom1, actt)
	integrate_neumann!(pdom2, actt)
	return nothing		
end

function integrate!(dom::Domain{Tuple{ProcessDomain{LinearElasticity, T1, TT1, ESF1, ESF3, D1}, ProcessDomain{HeatConduction, T2, TT2, ESF2, ESF4, D2}}}) where {T1,T2,TT1,TT2,ESF1,ESF2,ESF3,ESF4,D1,D2}
	Δt = dom.actt > 1 ? dom.timesteps[dom.actt]-dom.timesteps[dom.actt-1] : 1.0
	integrateTM!(dom.mma.elMats, dom.processes, dom.mma.U, dom.mma.Uprev, dom.actt, Δt)
	return nothing
end

function integrate!(::Type{LinearElasticity}, els::Vector{T}, elMats::Vector{Tuple{SMatrix{ENNODES,ENNODES,Float64,ENNODESSQ}, SVector{ENNODES,Float64}}}, dofmap, shapeFuns, U, Uprev, actt, Δt) where {T, ENNODES, ENNODESSQ}
	@threads for i in eachindex(els)
    	el = els[i]
    	matpars = el.matpars
    	elMats[i] = elStiffness(el, matpars, dofmap, U, shapeFuns, actt)
	end
	return nothing
end
function integrate!(::Type{HeatConduction}, els::Vector{T}, elMats::Vector{Tuple{SMatrix{ENNODES,ENNODES,Float64,ENNODESSQ}, SVector{ENNODES,Float64}}}, dofmap, shapeFuns, U, Uprev, actt, Δt) where {T, ENNODES, ENNODESSQ}
	@threads for i in eachindex(els)
    	el = els[i]
    	matpars = el.matpars
    	elMats[i] = elStiffnessT(el, matpars, dofmap, U, Uprev, shapeFuns, actt, Δt)
	end
	return nothing
end
function integrate!(elMats::Vector{Tuple{SMatrix{ENNODES,ENNODES,Float64,ENNODESSQ}, SVector{ENNODES,Float64}}}, pdom::ProcessDomain{P,T}, U, Uprev, actt, Δt) where {ENNODES,ENNODESSQ,P,T}
	els = pdom.els
	integrate!(P, els, elMats, pdom.dofmap, pdom.shapeFuns, U, Uprev, actt, Δt)
	return nothing		
end
function integrate!(dom::Domain{Tuple{PD}}) where {PD}
	Δt = dom.actt > 1 ? dom.timesteps[dom.actt]-dom.timesteps[dom.actt-1] : 1.0
	pdom = dom.processes[1]
	integrate!(dom.mma.elMats, pdom, dom.mma.U, dom.mma.Uprev, dom.actt, Δt)
	integrate_neumann!(pdom, dom.actt)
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
	mul!(Ftmp, Kglob[ucmap, cmap], ΔU[cmap])
	Ftmp .= F[ucmap] .- Ftmp
	Klgobuc = Kglob[ucmap, ucmap]
	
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

function solve!(dom::Domain)
	assembleSystem!(dom)
	solveSystem!(dom)
	return nothing
end

# Sum of squares of the element residual vectors for the element dofs in eldofs
function sumabs2Rint(elMats::Vector{Tuple{SMatrix{N, N, Float64, NN}, SVector{N, Float64}}}, eldofs) where {N,NN}
	s = 0.0
	for elMat in elMats
		Rint = elMat[2]
		for i in eldofs
			@inbounds s += Rint[i]^2
		end
	end
	return s
end

# Out-of-balance forces at the free dofs relative to the size of the element forces for the last
# assembled state. Forces and heat flows have different units, so each process is measured on its
# own and the largest value is returned.
function relativeResidual(dom::Domain)
	F = dom.mma.F
	isfree = trues(dom.ndofs)
	isfree[dom.cmap] .= false
	relres = 0.0
	offset = 0
	for pdom in dom.processes
		ndofs_el = size(pdom.dofmap,1)*length(pdom.els[1].inds)
		res = sqrt(sum(dof->isfree[dof] ? F[dof]^2 : 0.0, pdom.dofmap))
		ref = sqrt(sumabs2Rint(dom.mma.elMats, offset+1:offset+ndofs_el))
		if res > 0.0 || isnan(res)
			relres = max(relres, res/ref)
		end
		offset += ndofs_el
	end
	return relres
end

function updateTrialStates!(pdom::ProcessDomain{LinearElasticity, T1, T2, E, E2, D}, dom::Domain) where {T1,T2,E,E2,D}
	@threads for el in pdom.els
		updateTrialStates!(LinearElasticity, el, pdom.dofmap, dom.mma.U, pdom.shapeFuns, dom.actt)
	end
	return nothing
end

function updateTrialStates!(pdom::ProcessDomain{HeatConduction, T1, T2, E, E2, D}, dom::Domain) where {T1,T2,E,E2,D}
	@threads for el in pdom.els
		updateTrialStates!(HeatConduction, el, pdom.dofmap, dom.mma.U, pdom.shapeFuns, dom.actt)
	end
	return nothing
end
function updateTrialStates!(pdom1::ProcessDomain{LinearElasticity, T1, TT1, E1, E3, D1}, pdom2::ProcessDomain{HeatConduction, T2, TT2, E2, E4, D2}, dom::Domain) where {T1,TT1,E1,D1,T2,TT2,E2,D2,E3,E4}
	@threads for i in 1:pdom1.nels
		el1 = pdom1.els[i]
		el2 = pdom2.els[i]
		updateTrialStates!(LinearElasticity, HeatConduction, el1, el2, pdom1.dofmap, pdom2.dofmap, dom.mma.U, pdom1.shapeFuns, pdom2.shapeFuns, dom.actt)
	end
	return nothing
end

function updateTrialStates!(dom::Domain{Tuple{PD1,PD2}}) where {PD1<:ProcessDomain,PD2<:ProcessDomain}
	updateTrialStates!(dom.processes[1], dom.processes[2], dom)
	return nothing
end

function updateTrialStates!(dom::Domain{Tuple{PD}}) where {PD<:ProcessDomain}
	updateTrialStates!(first(dom.processes), dom)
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

function postSolve!(pdom::ProcessDomain{LinearElasticity, T}, U, actt) where {T}
	elPosts = [elPost(el, pdom.shapeFuns, actt) for el in pdom.els];
	assemblePost!(pdom.mma.σ, pdom.mma.σ_eq, pdom.mma.εpl, pdom.els, elPosts, pdom.nnodes)
	pdom.postdata.timesteps[actt].pdat[:U] .= transpose(U[pdom.dofmap])
	pdom.postdata.timesteps[actt].pdat[:σ] .= pdom.MMat \ pdom.mma.σ
	pdom.postdata.timesteps[actt].pdat[:σ_eq] .= pdom.MMat \ pdom.mma.σ_eq
	pdom.postdata.timesteps[actt].pdat[:εpl] .= pdom.MMat \ pdom.mma.εpl
	σ_avg_mat = pdom.postdata.timesteps[actt].pdat[:σ_avg]
	σ_eq_avg_mat = pdom.postdata.timesteps[actt].pdat[:σ_eq_avg]
	@threads for i in 1:pdom.nels
		el = pdom.els[i]
		σ_avg_mat[i,:] .= σ_avg(el, actt)
		σ_eq_avg_mat[i,:] .= σ_eq_avg(el, actt)
	end
	return nothing
end
function postSolve!(pdom::ProcessDomain{HeatConduction, T}, U, actt) where {T}
	elPosts = [elPostT(el, pdom.shapeFuns, actt) for el in pdom.els];
	assemblePostT!(pdom.mma.q, pdom.els, elPosts, pdom.nnodes)
	pdom.postdata.timesteps[actt].pdat[:ΔT] .= transpose(U[pdom.dofmap])
	pdom.postdata.timesteps[actt].pdat[:q] .= pdom.MMat \ pdom.mma.q
	return nothing
end

function postSolve!(dom::Domain{Tuple{PD}}) where {PD}
	postSolve!(dom.processes[1], dom.mma.U, dom.actt)
	return nothing
end
function postSolve!(dom::Domain{Tuple{PD1,PD2}}) where {PD1,PD2}
	postSolve!(dom.processes[1], dom.mma.U, dom.actt)
	postSolve!(dom.processes[2], dom.mma.U, dom.actt)
	return nothing
end

function saveHistory!(dom::Domain)
	updateTrialStates!(dom)
	foreach(el->saveHistory!(el, dom.actt), dom.processes[1].els) 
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
	str = "\nconvergence history"
	@info "Start Newton-Raphson iteration"
	while numit < 10
		assembleSystem!(dom)
		# The first iteration applies the Dirichlet values and always has to be solved. After that, the
		# residual shows convergence without another factorization. It cannot get small relative to the
		# element forces if these vanish (e.g. free thermal expansion), then normdU decides.
		if numit > 0
			relres = relativeResidual(dom)
			str *= @sprintf(", residual = %.4e", relres)
			relres <= 1e-10 && break
		end
		@info "Newton-Raphson iteration $(numit+1)"
		solveSystem!(dom)
		normdU = norm(dom.mma.ΔU)
		fill!(dom.mma.ΔU,0.0)
		strnormdU = @sprintf("%.4e", normdU) 
		str *= "\nstep $(numit+1): normdU = $strnormdU"
		numit += 1
		normdU <= 1e-8 && break
	end
	println(str)
	println()
	return nothing
end

function tsolve!(dom::Domain)
	dom.actt = 0
	fill!(dom.mma.U, 0.0)
	fill!(dom.mma.Uprev, 0.0)
	initStates!(dom)
	setBCandUCMaps!(dom)
	for t in dom.timesteps
		@info "newtonraphson solve t=$t"
		dom.actt += 1
		t1 = time()
		newtonraphson!(dom)
		dom.mma.Uprev .= dom.mma.U
		@info "Save history variables"
		@time saveHistory!(dom)
		@info "Postprocessing"
		@time postSolve!(dom)
		t2 = time()
		timestr = @sprintf("%.2f", t2-t1)
		@info "Analysis time $timestr seconds"
		println()
	end
	pop!(dom.mma.Kglob)
	pop!(dom.mma.luKglob)
	return nothing
end

end #module Domains