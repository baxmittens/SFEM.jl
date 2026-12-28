# Automatic tests, about one minute:
#   julia -t 4 test/runtests.jl
# or include("runtests.jl") in a running session. The examples are used as they are, only without plots.
# The reference results of OGS are in test/reference.
using Test, Logging, LinearAlgebra, Random
using SFEM, StaticArrays
import SFEM.Elements as El
import SFEM.Domains
import SFEM: LinearElasticity, HeatConduction, HydraulicFlow
import SFEM.Elements: MatPars, porousMedium
import SFEM.IntegrationRules: gaussSimplex

# Run an example in a module of its own and return the module. changes: variable => value replaces the (first) assignment
# of this variable in the file. Only warnings and errors are printed.
function runExample(file; changes...)
	changes = Dict{Symbol,Any}(:plotting=>false, changes...)
	function change(expr)
		if expr isa Expr && expr.head == :(=) && haskey(changes, expr.args[1])
			return Expr(:(=), expr.args[1], pop!(changes, expr.args[1]))
		end
		return expr
	end
	m = Module(:Example)
	Core.eval(m, :(include(path) = Base.include($m, path)))
	quietly(()->Base.include(change, m, joinpath(@__DIR__, file)))
	@assert isempty(changes) "$file does not contain: $(keys(changes))"
	return m
end
quietly(fun) = with_logger(()->redirect_stdout(fun, devnull), ConsoleLogger(stderr, Logging.Warn))
# The functions of a module that has just been created are too new to be called directly
get(m, name) = Base.invokelatest(getglobal, m, name)

result(pdom, step, key) = pdom.postdata.timesteps[step].pdat[key]
largest(A) = maximum(abs, A)

# Numbers of the lines which start with name, one row per line
function readReference(file, name="")
	lines = filter(l->startswith(l, name) && !startswith(l, "#"), readlines(joinpath(@__DIR__, "reference", file)))
	return reduce(vcat, [permutedims(parse.(Float64, split(l[length(name)+1:end]))) for l in lines])
end

# Largest relative error of the blocks of the THM element matrix, compared to central differences of the residual, and
# the largest block which is not zero although iscoupled is false
function tangentErrors(mp, p)
	Random.seed!(3)
	Ps = Tuple{LinearElasticity,HeatConduction,HydraulicFlow}
	state = El.ElementStateVars2D(Val{7}, Val{3})
	foreach(s->s.σ0 = SVector(-1e6,-2e6,-1.5e6,1e5), state.state)
	X = SMatrix{2,6}(0.0,0.0, 2.0,0.2, 0.3,1.5, 1.0,0.1, 1.15,0.85, 0.15,0.75)
	el6 = El.Tri{2,6,7,12}(X, SVector(1,2,3,4,5,6), state, mp)
	el3 = El.Tri{2,3,7,6}(X[:,SVector(1,2,3)], SVector(1,2,3), state, mp)
	shapeFuns(el) = El.EvaluatedShapeFunctions(El.RefEl(typeof(el)), gaussSimplex, 7)
	els, sfs = (el6,el3,el3), (shapeFuns(el6),shapeFuns(el3),shapeFuns(el3))
	dofmaps = (collect(reshape(1:12,2,6)), collect(reshape(13:15,1,3)), collect(reshape(16:18,1,3)))
	U     = vcat(1e-4*randn(12), 300.0.+10*rand(3), p*(1.0.+0.3*rand(3)))
	Uprev = vcat(1e-4*randn(12), 295.0.+10*rand(3), p*(0.8.+0.3*rand(3)))
	Uref  = vcat(zeros(12), fill(290.0,3), zeros(3))
	step = (actt=2, prevt=1, Δt=1e5, λ=0.7)
	system(U) = El.elSystem(Ps, els, sfs, dofmaps, U, Uprev, Uref, step)
	residual(U) = reduce(vcat, [Vector(Rint-Rext) for (Rint,Rext) in system(U)[2]])
	h = vcat(fill(1e-7,12), fill(1e-3,3), fill(abs(p)*1e-6,3))
	Kdiff = reduce(hcat, [(residual(U+h[j]*(1:18 .== j))-residual(U-h[j]*(1:18 .== j)))/2h[j] for j in 1:18])
	pairs, ranges = El.coupledPairs((LinearElasticity,HeatConduction,HydraulicFlow)), (1:12,13:15,16:18)
	relative(diff, ref) = iszero(diff) ? 0.0 : norm(diff)/norm(ref) # some couplings vanish for constant density
	errors = Dict((i,j)=>relative(K-Kdiff[ranges[i],ranges[j]], Kdiff[ranges[i],ranges[j]]) for ((i,j),K) in zip(pairs, system(U)[1]))
	missing_blocks = [norm(Kdiff[ranges[i],ranges[j]]) for i in 1:3, j in 1:3 if !haskey(errors,(i,j))]
	return maximum(values(errors)), maximum(missing_blocks, init=0.0)
end

steel(σy) = MatPars(7000.0, 450.0, 1e-5, 1e-5, 1e-5, 50.0, 50.0, 0.0, 2.1e11, 0.3, σy, 0)

@testset verbose=true "SFEM" begin

	### Material

	@testset "von Mises plasticity" begin
		mp = steel(2e8)
		vonMises(ε, εpl) = El.elasticStress(mp, ε, εpl)[3]
		εpl = SVector(1e-4, -3e-4, 2e-4)
		# elastic: no plastic strains, Hooke's law for plane strain
		ε = SVector(2e-4, 1e-4, 1e-4)
		E,ν = mp.E,mp.ν
		σ,εpl_new = El.response(mp, ε, zero(ε))
		@test εpl_new == zero(ε)
		@test σ ≈ E/((1+ν)*(1-2ν))*SVector((1-ν)*ε[1]+ν*ε[2], ν*ε[1]+(1-ν)*ε[2], (1-2ν)/2*ε[3])
		for ε in (SVector(4e-3,1e-3,2e-3), SVector(-1e-3,5e-3,-4e-3), SVector(0.0,0.0,1e-2))
			σ,εpl_new = El.response(mp, ε, εpl)
			@test vonMises(ε, εpl) > mp.σy
			@test vonMises(ε, εpl_new) ≈ mp.σy # back on the yield surface
			@test El.response(mp, ε, εpl_new)[1] ≈ σ # no further flow
			h = 1e-8
			ℂ = reduce(hcat, [(El.response(mp, ε+h*e, εpl)[1]-El.response(mp, ε-h*e, εpl)[1])/2h for e in eachcol(SMatrix{3,3}(1.0I))])
			@test El.materialTangent(mp, ε, εpl) ≈ ℂ rtol=1e-6
		end
	end

	### Tangent

	@testset "tangent of the THM element" begin
		El.bodyforceM(x, matpars, actt) = SVector{2,Float64}(0.3,-9.81)
		El.gravityH(x, matpars, actt) = SVector{2,Float64}(0.3,-9.81)
		clay = (ϱ_s=2685.0, c_s=576.5, λ_s=2.45, α_T=7e-6, E=6e9, ν=0.3, φ=0.245, k=1.19e-15, μ=0.0012, α_B=0.6, ϱ_w=1095.0, c_w=4200.0, λ_w=0.6,
			β_wp=3.2e-10, β_wT=5e-4, p_w0=7.5e6, T_w0=298.15)
		for (name,mp,p) in (
			("saturated, constant density", MatPars(2000.0,1000.0,1e-5,1e-5,1e-5,1.5,1.5,0.0,1e7,0.3,Inf,0, k_Hx=1e-14, S=1e-9, β=1e-4), 5e6),
			("saturated, variable density", porousMedium(; clay...), 5e6),
			("unsaturated, χ = S", porousMedium(; clay..., vG_m=0.4, vG_p=42e6), -2e7),
			("unsaturated, no suction in the mechanics", porousMedium(; clay..., vG_m=0.4, vG_p=42e6, χ_S=Inf), -2e7),
			("unsaturated, limits of S, χ = S²", porousMedium(; clay..., vG_m=0.5, vG_p=1e7, χ_S=2.0, S_res=0.1, S_max=0.95), -2e7),
			("unsaturated, plastic", porousMedium(; clay..., vG_m=0.4, vG_p=42e6, σy=8e5), -2e7))
			@testset "$name" begin
				err, missing_block = Base.invokelatest(tangentErrors, mp, p)
				@test err < 1e-4
				@test missing_block == 0.0 # iscoupled is complete
			end
		end
	end

	### Exact solutions

	@testset "patch test $order" for order in ("p1p1","p2p1","p2p2","p3p1","p3p3")
		m = runExample("patchtest_$order.jl")
		mp, dom, ts = get(m,:matpars), get(m,:dom), get(m,:ts)
		mech, heat = dom.processes
		ΔT = Base.invokelatest(get(m,:bodyforceT), nothing, mp, 2)*ts[2]/(mp.ϱ*mp.c_p)
		σ = Base.invokelatest(get(m,:fun_neumann_M), nothing, 2)[1]
		εx = (1-mp.ν^2)/mp.E*σ + (1+mp.ν)*mp.α_Tx*ΔT
		εy = -mp.ν*(1+mp.ν)/mp.E*σ + (1+mp.ν)*mp.α_Tx*ΔT
		@test result(heat,2,:ΔT) ≈ fill(ΔT, heat.nnodes)
		@test result(mech,2,:U) ≈ mech.nodes[:,1:2].*[εx εy]
		σref = mp.E*mp.α_Tx*ΔT # stress of the restrained expansion, the size of the round-off
		@test largest(result(mech,2,:σ_avg) .- [σ 0.0 0.0]) < 1e-9*max(σ, σref)
		@test largest(result(mech,2,:σ) .- [σ 0.0 0.0]) < 1e-9*max(σ, σref) # projected to the nodes
	end

	@testset "hydrostatic pressure" begin
		m = runExample("hydrostatic_p1.jl")
		pdom = only(get(m,:dom).processes)
		exact = 1000.0*9.81*(1.0.-pdom.nodes[:,2])
		@test result(pdom,1,:p) ≈ exact
		@test largest(result(pdom,1,:qH)) < 1e-12*1e-14*1000*9.81*1e3 # no flow
	end

	@testset "consolidation (Terzaghi)" begin
		m = runExample("terzaghi_p2p1.jl")
		mech, hydr = get(m,:dom).processes
		mp, ts, p0 = get(m,:matpars), get(m,:ts), get(m,:p0)
		y = hydr.nodes[:,2]
		exact(i) = 1000.0*9.81*(1.0.-y) .+ [Base.invokelatest(get(m,:terzaghi), yi, ts[i]) for yi in y]
		for (i,tol) in ((10,0.05),(20,0.03),(30,0.03),(length(ts),0.03)) # error of the time discretization, decreases with Δt
			@test largest(result(hydr,i,:p)-exact(i)) < tol*p0
		end
		# The effective stress carries the load which the water has lost. Total stress: σ - α_B*p
		i = 20
		σ22 = result(mech,i,:σ_avg)[:,2]
		pavg = [sum(result(hydr,i,:p)[el.inds])/3 for el in hydr.els]
		yavg = [sum(el.nodes[2,1:3])/3 for el in hydr.els]
		@test largest(σ22 .- mp.α_B*pavg .+ 1e5 .+ mp.ϱ*9.81*(1.0.-yavg)) < 1e-2*1e5
	end

	@testset "heated column" begin
		m = runExample("heated_column_p2p1p1.jl")
		mech, heat, hydr = get(m,:dom).processes
		n, y = length(get(m,:ts)), heat.nodes[:,2]
		hydrostatic = 1000.0*9.81*(1.0.-y)
		@test result(hydr,1,:p) ≈ hydrostatic
		@test maximum(maximum(result(hydr,i,:p)-hydrostatic) for i in 1:n) > 1e3 # heating raises the pressure
		@test result(heat,n,:ΔT) ≈ 50.0*(1.0.-y) rtol=1e-3 # steady at the end
		@test largest(result(heat,n,:q) .- [0.0 -50.0*get(m,:matpars).k_y]) < 1e-2*50.0*get(m,:matpars).k_y # q = k*∇T at the nodes
	end

	### Comparison with OGS

	@testset "plastic beam: OGS" begin
		m = runExample("ogs/example2.jl", mesh=:(GmshMesh(modelpath("beam_grob_tri3.msh"))))
		pdom = only(get(m,:dom).processes)
		ref = readReference("ogs_beam_grob_tri3.txt")
		@test result(pdom,6,:U) ≈ ref[:,2:3] rtol=1e-8
		@test result(pdom,11,:U) ≈ ref[:,4:5] rtol=1e-8
		@test largest(result(pdom,11,:εpl)) > 1e-3 # it is really plastic
		vonMises((s11,s22,s12)) = sqrt(1.5*(s11^2 + s22^2 + (s11+s22)^2 + 2*s12^2)) # of the stress deviator
		σvM = [vonMises(ip.σ_eq[11]) for el in pdom.els for ip in el.state.state]
		@test maximum(σvM) ≈ get(m,:σy)
	end

	if isnothing(Base.find_package("VTUFileHandler"))
		@warn "The comparison with example1 of OGS is skipped, it needs VTUFileHandler"
	else
		@testset "repository, THM (example1): OGS" begin
			m = runExample("ogs/example1.jl", nts=:(length(resize!(ts, 23))))
			mech, heat, hydr = get(m,:dom).processes
			@test last(get(m,:ts)) ≈ only(readReference("ogs_example1_20a.txt", "time"))
			meshM, meshTH = get(m,:meshM), get(m,:meshTH)
			num = Dict(n=>k for (cM,cTH) in zip(meshM.connectivity, meshTH.connectivity) for (n,k) in zip(cM[1:3],cTH))
			ref = readReference("ogs_example1_20a.txt", "node")
			nodes = Int.(ref[:,1])
			nodesTH = [num[n] for n in nodes]
			T = result(heat,23,:ΔT)[nodesTH]
			@test result(mech,23,:U)[nodes,:] ≈ ref[:,2:3] rtol=1e-6
			@test T ≈ ref[:,4] rtol=1e-10
			@test T-result(heat,1,:ΔT)[nodesTH] ≈ ref[:,5] rtol=1e-6
			@test result(hydr,23,:p)[nodesTH] ≈ ref[:,6] rtol=1e-8
			ref = readReference("ogs_example1_20a.txt", "element")
			@test result(mech,23,:σ_avg)[Int.(ref[:,1]),:] ≈ ref[:,2:4] rtol=1e-8
		end
	end

	### Newton iteration

	@testset "step without convergence" begin
		m = runExample("ogs/example2.jl", mesh=:(GmshMesh(modelpath("beam_grob_tri3.msh"))))
		dom = get(m,:dom)
		pdom = only(dom.processes)
		U = [copy(result(pdom,i,:U)) for i in 1:11]
		foreach(ts->foreach(A->fill!(A,0.0), values(ts.pdat)), pdom.postdata.timesteps)
		dom.maxiter = 3
		@test_throws ErrorException with_logger(()->redirect_stdout(()->Domains.tsolve!(dom), devnull), NullLogger())
		failed = findfirst(i->i > 1 && iszero(result(pdom,i,:U)), 1:11)
		@test failed > 2
		@test all(i->result(pdom,i,:U) ≈ U[i], 1:failed-1) # the steps before remain available
		dom.maxiter = 10
		quietly(()->Domains.tsolve!(dom)) # the domain can be used again
		@test result(pdom,11,:U) ≈ U[11]
	end

end
