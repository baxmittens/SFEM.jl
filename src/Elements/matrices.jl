# Not used anymore (both methods), replaced by DetJs
function smallDet(M::SMatrix{2,2,Float64,4})
	@inbounds return (M[1,1]*M[2,2] - M[1,2]*M[2,1])
end
function smallDet(M::SMatrix{3,3,Float64,9})
	@inbounds return (M[1,1]*(M[2,2]*M[3,3]-M[2,3]*M[3,2]) - M[1,2]*(M[2,1]*M[3,3]-M[2,3]*M[3,1]) + M[1,3]*(M[2,1]*M[3,2]-M[2,2]*M[3,1]))
end

function NMat(N::SVector{2,Float64})
    return @SMatrix [
        N[1]  0.0   N[2]  0.0
        0.0   N[1]  0.0   N[2]
    ]
end
function NMat(N::SVector{3,Float64})
    return @SMatrix [
        N[1]  0.0   N[2]  0.0   N[3]    0.0
        0.0   N[1]  0.0   N[2]  0.0     N[3]
    ]
end
function NMat(N::SVector{4,Float64})
    return @SMatrix [
        N[1]  0.0   N[2]  0.0   N[3]    0.0   N[4]  0.0
        0.0   N[1]  0.0   N[2]  0.0     N[3]  0.0   N[4]
    ]
end
function NMat(N::SVector{6,Float64})
    return @SMatrix [
        N[1]  0.0   N[2]  0.0   N[3]    0.0     N[4]  0.0   N[5]  0.0   N[6]    0.0 
        0.0   N[1]  0.0   N[2]  0.0     N[3]    0.0   N[4]  0.0   N[5]  0.0     N[6]
    ]
end
function NMat(N::SVector{10,Float64})
    return @SMatrix [
        N[1]  0.0   N[2]  0.0   N[3]    0.0     N[4]  0.0   N[5]  0.0   N[6]    0.0   N[7]    0.0     N[8]  0.0   N[9]  0.0   N[10]    0.0 
        0.0   N[1]  0.0   N[2]  0.0     N[3]    0.0   N[4]  0.0   N[5]  0.0     N[6]  0.0     N[7]    0.0   N[8]  0.0   N[9]  0.0     N[10]
    ]
end

function Blin0(::Type{Tri{2, 3, NIPs, 6}}, gradN::SMatrix{3,2,Float64,6}) where {NIPs}
    return @SMatrix [
        gradN[1,1]  0.0        gradN[2,1]  0.0        gradN[3,1]  0.0
        0.0         gradN[1,2] 0.0         gradN[2,2] 0.0         gradN[3,2]
        gradN[1,2]  gradN[1,1] gradN[2,2]  gradN[2,1] gradN[3,2]  gradN[3,1]
    ]
end
function Blin0(::Type{Tri{2,6,NIPs,12}}, gradN::SMatrix{6,2,Float64,12}) where {NIPs}
    return @SMatrix [
        gradN[1,1]  0.0        gradN[2,1]  0.0        gradN[3,1]  0.0 			gradN[4,1]  0.0        gradN[5,1]  0.0        gradN[6,1]  0.0	
        0.0         gradN[1,2] 0.0         gradN[2,2] 0.0         gradN[3,2]	0.0         gradN[4,2] 0.0         gradN[5,2] 0.0         gradN[6,2]
        gradN[1,2]  gradN[1,1] gradN[2,2]  gradN[2,1] gradN[3,2]  gradN[3,1]	gradN[4,2]  gradN[4,1] gradN[5,2]  gradN[5,1] gradN[6,2]  gradN[6,1]
    ]
end
function Blin0(::Type{Tri{2,10,NIPs,20}}, gradN::SMatrix{10,2,Float64,20}) where {NIPs}
    return @SMatrix [
        gradN[1,1]  0.0        gradN[2,1]  0.0        gradN[3,1]  0.0           gradN[4,1]  0.0        gradN[5,1]  0.0        gradN[6,1]  0.0   gradN[7,1]  0.0   gradN[8,1]  0.0        gradN[9,1]  0.0   gradN[10,1]  0.0   
        0.0         gradN[1,2] 0.0         gradN[2,2] 0.0         gradN[3,2]    0.0         gradN[4,2] 0.0         gradN[5,2] 0.0         gradN[6,2]    0.0       gradN[7,2]    0.0    gradN[8,2] 0.0   gradN[9,2] 0.0    gradN[10,2]
        gradN[1,2]  gradN[1,1] gradN[2,2]  gradN[2,1] gradN[3,2]  gradN[3,1]    gradN[4,2]  gradN[4,1] gradN[5,2]  gradN[5,1] gradN[6,2]  gradN[6,1]    gradN[7,2]  gradN[7,1]    gradN[8,2]  gradN[8,1] gradN[9,2]  gradN[9,1] gradN[10,2]  gradN[10,1]
    ]
end

# Not used anymore (all methods), the blocks of the coupled processes are assembled separately
function combine(Kuu::SMatrix{6,6,T,36}, KuT::SMatrix{6,3,T,18}, KTT::SMatrix{3,3,T,9}) where {T}
    return vcat(hcat(Kuu, KuT), hcat(zeros(SMatrix{3,6,Float64,18}), KTT))
end
function combine(Kuu::SMatrix{12,12,T,144}, KuT::SMatrix{12,6,T,72}, KTT::SMatrix{6,6,T,36}) where {T}
    return vcat(hcat(Kuu, KuT), hcat(zeros(SMatrix{6,12,Float64,72}), KTT))
end
function combine(Kuu::SMatrix{12,12,T,144}, KuT::SMatrix{12,3,T,36}, KTT::SMatrix{3,3,T,9}) where {T}
    return vcat(hcat(Kuu, KuT), hcat(zeros(SMatrix{3,12,Float64,36}), KTT))
end
function combine(Kuu::SMatrix{20,20,T,400}, KuT::SMatrix{20,10,T,200}, KTT::SMatrix{10,10,T,100}) where {T}
    return vcat(hcat(Kuu, KuT), hcat(zeros(SMatrix{10,20,Float64,200}), KTT))
end
function combine(Kuu::SMatrix{20,20,T,400}, KuT::SMatrix{20,3,T,60}, KTT::SMatrix{3,3,T,9}) where {T}
    return vcat(hcat(Kuu, KuT), hcat(zeros(SMatrix{3,20,Float64,60}), KTT))
end

function MaterialStiffness(::Type{Val{2}}, matpars::MatPars)
	E,ν = matpars.E, matpars.ν
    # plane strain
    fac = E/((1+ν)*(1-2*ν))
    return fac*SMatrix{3,3,Float64,9}(1.0-ν,ν,0.,ν,1.0-ν,0.,0.,0.,(1.0-2.0*ν)/2.0)
end
function thermal_conductivity(::Type{Val{2}}, matpars::MatPars)
    return SMatrix{2,2,Float64,4}(matpars.k_x,0.,0.,matpars.k_y)
end
function hydraulic_conductivity(::Type{Val{2}}, matpars::MatPars)
    return SMatrix{2,2,Float64,4}(matpars.k_Hx,0.,0.,matpars.k_Hy)
end
# Not used anymore: only by response1, response uses α_Tx, α_Ty, α_Tz directly
function thermal_expansivity(::Type{Val{2}}, matpars::MatPars)
    # plane strain: the suppressed out-of-plane expansion acts in-plane via ν
    ν,α_Tz = matpars.ν,matpars.α_Tz
    return SVector{3,Float64}(matpars.α_Tx+ν*α_Tz,matpars.α_Ty+ν*α_Tz,0.0)
end

@generated function Jacobis(elX0::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}, d𝐍s::NTuple{NIPs, SMatrix{NNODES,DIM2,Float64,DIM2timesNNodes}}) where {DIM,DIM2,NNODES, DIMtimesNNodes,DIM2timesNNodes, NIPs}
    exprs = Vector{Expr}()
    for ip = 1:NIPs
        push!(exprs, :(elX0*d𝐍s[$ip]))
    end
    tup = (Expr(:tuple, exprs...))
    return quote
        return $tup
    end
end
@generated function DetJs(Js::NTuple{NIPs, SMatrix{N,NN,Float64,NtimesNN}}) where {NIPs, N, NN, NtimesNN}
    exprs = Vector{Expr}()
    for ip = 1:NIPs
        push!(exprs, :(det(Js[$ip])))
    end
    tup = (Expr(:tuple, exprs...))
    return quote
        return $tup
    end
end

@generated function elX0s(elX0::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}, 𝐍s::NTuple{NIPs, SVector{NNODES,Float64}}) where {DIM,NNODES, DIMtimesNNodes, NIPs}
    exprs = Vector{Expr}()
    for ip = 1:NIPs
        push!(exprs, :(elX0 * 𝐍s[$ip]))
    end
    tup = (Expr(:tuple, exprs...))
    return quote
        return $tup
    end
end

@generated function elInvJs(Js::NTuple{NIPs, SMatrix{N,N,Float64,NtimesN}}) where {NIPs, N, NtimesN}
    exprs = Vector{Expr}()
    for ip = 1:NIPs
        push!(exprs, :(inv(Js[$ip])))
    end
    tup = (Expr(:tuple, exprs...))
    return quote
        return $tup
    end
end
@generated function Grad𝐍s(d𝐍s::NTuple{NIPs, SMatrix{NNODES,DIM,Float64,DIMtimesNNodes}}, invJs::NTuple{NIPs, SMatrix{DIM,DIM,Float64,DIMtimesDIM}}) where {DIM,NNODES, DIMtimesNNodes, NIPs, DIMtimesDIM}
    exprs = Vector{Expr}()
    for ip = 1:NIPs
        push!(exprs, :(d𝐍s[$ip]*invJs[$ip]))
    end
    tup = (Expr(:tuple, exprs...))
    return quote
        return $tup
    end
end
# Not used anymore: Blin0 is called for each integration point in processes.jl
@generated function el𝐁s(::Type{Tri{DIM, NNODES, NIPs, DIMtimesNNodes}}, grad𝐍s::NTuple{NIPs, SMatrix{NNODES,DIM,Float64,DIMtimesNNodes}}) where {DIM,NNODES, DIMtimesNNodes, NIPs}
    exprs = Vector{Expr}()
    for ip = 1:NIPs
        push!(exprs, :(Blin0(Tri{$DIM, $NNODES, $NIPs, $DIMtimesNNodes}, grad𝐍s[$ip])))
    end
    tup = (Expr(:tuple, exprs...))
    return quote
        return $tup
    end
end
