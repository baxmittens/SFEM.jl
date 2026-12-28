# only for checking materialTangent by finite differences
@generated function grad(f::Function,σ::SVector{3,Float64})
	exprs = Vector{Expr}()
	for j = 1:3
		push!(exprs, :((f(σ+αs[:,$j])[1]-fσ)./h))
	end
	return quote
		h = 10.0^-12
		αs = SMatrix{3,3,Float64,9}(LinearAlgebra.I)*h
		fσ = f(σ)[1]
		σs = $(Expr(:tuple, exprs...))
		return SMatrix{3,3,Float64,9}(σs[1]...,σs[2]...,σs[3]...)
	end
end

# scalar argument, derivative of the stress with respect to the temperature in processes.jl
function grad(f::Function,σ::Float64)
	h = 1e-8
	gradσ = (f(σ+h)[1]-f(σ)[1])/h
	return gradσ
end

using LinearAlgebra, StaticArrays

# Plane strain (ε33 = 0), von Mises plasticity without hardening.
# Strains are stored as (ε11, ε22, γ12). J2 flow is volume preserving, so the out-of-plane
# plastic strain needs no storage: εpl33 = -(εpl11 + εpl22).

# Pressure p, deviator (s11, s22, s12) and von Mises stress of the stress belonging to the
# elastic strain εtr - εpl - εth, including the out-of-plane components. σ0 = (σ11, σ22, σ33, σ12) is the initial 
# stress, i.e. the stress for εtr = εpl = εth = 0.
const NOSTRESS = zero(SVector{4,Float64})
function elasticStress(matpars, εtr::SVector{3,Float64}, εpl::SVector{3,Float64}, ΔT=0.0, σ0=NOSTRESS)
    E, ν = matpars.E, matpars.ν
    G = E/(2*(1+ν))
    K = E/(3*(1-2*ν))
    e11 = εtr[1] - εpl[1] - matpars.α_Tx*ΔT
    e22 = εtr[2] - εpl[2] - matpars.α_Ty*ΔT
    e33 = εpl[1] + εpl[2] - matpars.α_Tz*ΔT
    γ12 = εtr[3] - εpl[3]
    evol = e11 + e22 + e33
    p0 = (σ0[1] + σ0[2] + σ0[3])/3
    s = SVector{3,Float64}(2*G*(e11-evol/3) + σ0[1]-p0, 2*G*(e22-evol/3) + σ0[2]-p0, G*γ12 + σ0[4])
    s33 = -(s[1] + s[2])
    seq = sqrt(1.5*(s[1]^2 + s[2]^2 + s33^2 + 2*s[3]^2))
    return K*evol + p0, s, seq
end

# In-plane components of the stress deviator (s33 = -(s11 + s22)); εpl is the updated plastic strain
function σ_eq(matpars, εtr::SVector{3,Float64}, εpl::SVector{3,Float64}, ΔT=0.0, σ0=NOSTRESS)
    return elasticStress(matpars, εtr, εpl, ΔT, σ0)[2]
end

# Radial return; returns the stress and the updated plastic strain
function response(matpars, εtr::SVector{3,Float64}, εpl::SVector{3,Float64}, ΔT=0.0, σ0=NOSTRESS)
    σy = matpars.σy
    p, s, seq = elasticStress(matpars, εtr, εpl, ΔT, σ0)
    m = SVector{3,Float64}(1.0, 1.0, 0.0)
    if seq <= σy
        return s + p*m, εpl
    end
    G = matpars.E/(2*(1+matpars.ν))
    Δλ = (seq - σy)/(3*G)
    # factor 2 on the shear component, since γ12 = 2ε12
    Δεpl = 1.5*Δλ/seq*SVector{3,Float64}(s[1], s[2], 2*s[3])
    return σy/seq*s + p*m, εpl + Δεpl
end

# Consistent (algorithmic) tangent dσ/dεtr of response
function materialTangent(matpars, εtr::SVector{3,Float64}, εpl::SVector{3,Float64}, ΔT=0.0, σ0=NOSTRESS)
    σy = matpars.σy
    _, s, seq = elasticStress(matpars, εtr, εpl, ΔT, σ0)
    # At the start of a load step, all points that yielded before lie exactly on the yield surface.
    # Without the tolerance, round-off decides there between elastic and (singular) plastic tangent.
    if seq <= σy*(1+1e-8)
        return MaterialStiffness(Val{2}, matpars)
    end
    E, ν = matpars.E, matpars.ν
    G = E/(2*(1+ν))
    K = E/(3*(1-2*ν))
    m = SVector{3,Float64}(1.0, 1.0, 0.0)
    mm = m*transpose(m)
    Idev = SMatrix{3,3,Float64,9}(1.0,0.,0.,0.,1.0,0.,0.,0.,0.5) - mm/3
    n = sqrt(1.5)/seq*s # s/|s|
    return K*mm + 2*G*σy/seq*(Idev - n*transpose(n))
end
function elFM(fun::Function, 𝐍, X0, detJ, w::Float64, actt)
	dVw = detJ*w
	return transpose(NMat(𝐍))*fun(X0, actt)*dVw
end

@generated function elFM(::Type{Val{NIPs}}, ::Type{Val{NNODES}}, ::Type{Val{DIM}}, fun, 𝐍s, X0s, detJs, wips, actt) where {NIPs, NNODES, DIM}
	DIMTimesNNODES = DIM*NNODES
	body = Expr(:block)
	for ip in 1:NIPs
		push!(body.args, quote
			qe += elFM(fun, 𝐍s[$ip], X0s[$ip], detJs[$ip], wips[$ip], actt)
		end)
	end
	return quote
        qe = zero(SVector{$DIMTimesNNODES,Float64})
        $body
        return qe
	end
end

function elFM(fun::Function, el::Line{DIM, NNODES, NIPs, DIMtimesNNodes}, d𝐍s::NTuple{NIPs, SMatrix{NNODES,DIM2,Float64,DIM2timesNNodes}}, 𝐍s::NTuple{NIPs, SVector{NNODES,Float64}}, elX0::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}, wips::SVector{NIPs,Float64}, actt) where {DIM, DIM2, NNODES, NIPs, DIMtimesNNodes, DIM2timesNNodes}
	X0s = elX0s(elX0, 𝐍s)
	Js = Jacobis(elX0, d𝐍s)
	detJs = ntuple(ip->norm(Js[ip]), NIPs)
	@assert all(detJs .> 0) "error: det(J) < 0"
	return elFM(Val{NIPs}, Val{NNODES}, Val{DIM}, fun, 𝐍s, X0s, detJs, wips, actt)
end

function elFM(fun::Function, el::Line{DIM, NNODES, NIPs, DIMtimesNNodes}, shapeFuns, actt) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	return elFM(fun, el, shapeFuns.d𝐍s, shapeFuns.𝐍s, el.nodes, shapeFuns.wips, actt)
end

function ipMass(𝐍, detJ, w)
	dVw = detJ*w
	return 𝐍*transpose(𝐍)*dVw
end

@generated function elMass(::Type{Val{NIPs}},::Type{Val{NNODES}}, 𝐍s, detJs, wips) where {NIPs,NNODES}
	NNODESSQ = NNODES*NNODES
	body = Expr(:block)
	for ip in 1:NIPs
		push!(body.args, quote
			Me += ipMass(𝐍s[$ip], detJs[$ip], wips[$ip])
		end)
	end
	return quote
        Me = zero(SMatrix{NNODES,NNODES,Float64,$NNODESSQ})
        $body
        return Me
	end
end

function elMass(el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}, d𝐍s::NTuple{NIPs, SMatrix{NNODES,DIM,Float64,DIMtimesNNodes}}, 𝐍s::NTuple{NIPs, SVector{NNODES,Float64}}, elX0::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}, wips::SVector{NIPs,Float64}) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	Js = Jacobis(elX0, d𝐍s)
	detJs = DetJs(Js)
	@assert all(detJs .> 0) "error: det(J) < 0"
	return elMass(Val{NIPs}, Val{NNODES}, 𝐍s, detJs, wips)
end

function elMass(el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}, shapeFuns) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	𝐍s = shapeFuns.𝐍s
	d𝐍s = shapeFuns.d𝐍s
	wips = shapeFuns.wips
	elX0 = el.nodes
	return elMass(el, d𝐍s, 𝐍s, elX0, wips)
end

function elPost(𝐍, vals, detJ, w::Float64)
	dVw = detJ*w
	return 𝐍*transpose(vals)*dVw
end

@generated function elPost(::Type{Val{NIPs}}, ::Type{Val{NNODES}}, state, 𝐍s, detJs, wips, actt) where {NIPs, NNODES}
	NNODES3 = NNODES*3
	body = Expr(:block)
	for ip in 1:NIPs
		push!(body.args, quote
			σe += elPost(𝐍s[$ip], state[$ip].σ[actt], detJs[$ip], wips[$ip])
			σeeq += elPost(𝐍s[$ip], state[$ip].σ_eq[actt], detJs[$ip], wips[$ip])
			εple += elPost(𝐍s[$ip], state[$ip].εpl[actt], detJs[$ip], wips[$ip])
		end)
	end
	return quote
        σe = zero(SMatrix{NNODES,3,Float64,$NNODES3})
        σeeq = zero(SMatrix{NNODES,3,Float64,$NNODES3})
        εple = zero(SMatrix{NNODES,3,Float64,$NNODES3})
        $body
        return σe,σeeq,εple
	end
end

function elPost(el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}, d𝐍s::NTuple{NIPs, SMatrix{NNODES,DIM,Float64,DIMtimesNNodes}}, 𝐍s::NTuple{NIPs, SVector{NNODES,Float64}}, elX0::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}, wips::SVector{NIPs,Float64}, actt) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	Js = Jacobis(elX0, d𝐍s)
	detJs =  DetJs(Js)
	@assert all(detJs .> 0) "error: det(J) < 0"
	return elPost(Val{NIPs}, Val{NNODES}, el.state.state, 𝐍s, detJs, wips, actt)
end

function elPost(el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}, shapeFuns, actt) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	return elPost(el, shapeFuns.d𝐍s, shapeFuns.𝐍s, el.nodes, shapeFuns.wips, actt)
end