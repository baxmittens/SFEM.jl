module Elements

using StaticArrays
import LinearAlgebra
import ...SFEM: Process, LinearElasticity, HeatConduction, HydraulicFlow

"""
    bodyforceT(x, matpars, actt)

Heat source per volume, 0 by default. Loads are redefined for each computation:
```julia
import SFEM.Elements: bodyforceT
bodyforceT(x, matpars, actt) = matpars.materialID == 3 ? 10.0 : 0.0
```
`x` is the position and `actt` the number of the time step. The result has to be a `Float64`. Global variables which are
used here should be `const`.
"""
function bodyforceT(x, matpars, actt)
	return 0.0
end
"""
    bodyforceM(x, matpars, actt)

Body force per mass as `SVector{2,Float64}`, 0 by default. It is multiplied by the density of the medium.
"""
function bodyforceM(x, matpars, actt)
	return SVector{2,Float64}(0.0,0.0)
end
# Fluid source (volume per volume and time)
"""
    bodyforceH(x, matpars, actt)

Source of water, volume per volume and time, 0 by default.
"""
function bodyforceH(x, matpars, actt)
	return 0.0
end
# Gravitational acceleration acting on the pore fluid with density matpars.ϱ_w
"""
    gravityH(x, matpars, actt)

Gravity acting on the pore water as `SVector{2,Float64}`, 0 by default. The gravity of the medium is `bodyforceM`.
"""
function gravityH(x, matpars, actt)
	return SVector{2,Float64}(0.0,0.0)
end

abstract type GenericRefElement
end
abstract type ContinuumRefElement <: GenericRefElement
end
abstract type TriRefElement <: ContinuumRefElement
end
abstract type LineRefElement <: GenericRefElement
end

include("./Elements/ShapeFunctions.jl")

struct Line2Ref <: LineRefElement
	nodes::SMatrix{1,2,Float64,2}
	shapeFuns::Tuple
	dshapeFuns::Tuple
	pOrder::Int
	function Line2Ref()
		pOrder = 1
		nodes = SMatrix{1,2,Float64,2}(-1.0, 1.0)
		shapeFuns = shape_functions(TriRefElement, nodes, Val{pOrder})
		dshapeFuns = ntuple(i_sf->ntuple(dir->DensePolynomials.diff(shapeFuns[i_sf], dir), 1), 2)
		return new(nodes, shapeFuns, dshapeFuns, pOrder)
	end
end

struct Line3Ref <: LineRefElement
	nodes::SMatrix{1,3,Float64,3}
	shapeFuns::Tuple
	dshapeFuns::Tuple
	pOrder::Int
	function Line3Ref()
		pOrder = 2
		nodes = SMatrix{1,3,Float64,3}(-1.0, 0.0, 1.0)
		shapeFuns = shape_functions(TriRefElement, nodes, Val{pOrder})
		dshapeFuns = ntuple(i_sf->ntuple(dir->DensePolynomials.diff(shapeFuns[i_sf], dir), 1), 3)
		return new(nodes, shapeFuns, dshapeFuns, pOrder)
	end
end

struct Line4Ref <: LineRefElement
	nodes::SMatrix{1,4,Float64,4}
	shapeFuns::Tuple
	dshapeFuns::Tuple
	pOrder::Int
	function Line4Ref()
		pOrder = 3
		nodes = SMatrix{1,4,Float64,4}(-1.0, -1/3, 1/3, 1.0)
		shapeFuns = shape_functions(TriRefElement, nodes, Val{pOrder})
		dshapeFuns = ntuple(i_sf->ntuple(dir->DensePolynomials.diff(shapeFuns[i_sf], dir), 1), 4)
		return new(nodes, shapeFuns, dshapeFuns, pOrder)
	end
end

struct Tri3Ref <: TriRefElement
	nodes::SMatrix{2,3,Float64,6}
	shapeFuns::Tuple
	dshapeFuns::Tuple
	pOrder::Int
	function Tri3Ref()
		pOrder = 1
		nodes = SMatrix{2,3,Float64,6}(0.,0.,1.,0.,0.,1.)
		shapeFuns = shape_functions(TriRefElement, nodes, Val{pOrder})
		dshapeFuns = ntuple(i_sf->ntuple(dir->DensePolynomials.diff(shapeFuns[i_sf], dir), 2), 3)
		return new(nodes, shapeFuns, dshapeFuns, pOrder)
	end
end

struct Tri6Ref <: TriRefElement
	nodes::SMatrix{2,6,Float64,12}
	shapeFuns::Tuple
	dshapeFuns::Tuple
	pOrder::Int
	function Tri6Ref()
		pOrder = 2
		nodes = SMatrix{2,6,Float64,12}(0.,0.,1.,0.,0.,1.,.5,0.,.5,.5,.0,.5)
		shapeFuns = shape_functions(TriRefElement, nodes, Val{pOrder})
		dshapeFuns = ntuple(i_sf->ntuple(dir->DensePolynomials.diff(shapeFuns[i_sf], dir), 2), 6)
		return new(nodes, shapeFuns, dshapeFuns, pOrder)
	end
end


struct Tri10Ref <: TriRefElement
	nodes::SMatrix{2,10,Float64,20}
	shapeFuns::Tuple
	dshapeFuns::Tuple
	pOrder::Int
	function Tri10Ref()
		pOrder = 3
		nodes = SMatrix{2,10,Float64,20}(0,0,1,0,0,1,1/3,0,2/3,0,2/3,1/3,1/3,2/3,0,2/3,0,1/3,1/3,1/3)
		shapeFuns = shape_functions(TriRefElement, nodes, Val{pOrder})
		dshapeFuns = ntuple(i_sf->ntuple(dir->DensePolynomials.diff(shapeFuns[i_sf], dir), 2), 10)
		return new(nodes, shapeFuns, dshapeFuns, pOrder)
	end
end

dim(el::C) where {C<:GenericRefElement} = size(el.nodes,1)
nnodes(el::C) where {C<:GenericRefElement} = size(el.nodes,2)


abstract type GenericElement{DIM, NNODES, NIPs, DIMtimesNNodes}
end
abstract type ContinuumElement{DIM, NNODES, NIPs, DIMtimesNNodes} <: GenericElement{DIM, NNODES, NIPs, DIMtimesNNodes}
end

mutable struct IPStateVars2D
	σ::Vector{SVector{3,Float64}}
	σ_eq::Vector{SVector{3,Float64}}
	εpl::Vector{SVector{3,Float64}}
	q::Vector{SVector{2,Float64}}
	qH::Vector{SVector{2,Float64}} # empty without HydraulicFlow
	S::Vector{Float64} # saturation, empty without HydraulicFlow
	σ0::SVector{4,Float64} # initial stress (σ11, σ22, σ33, σ12)
	σtr::SVector{3,Float64}
	σ_eq_tr::SVector{3,Float64}
	εpltr::SVector{3,Float64}
	qtr::SVector{2,Float64}
	MΔTtr::SVector{3,Float64}
	qHtr::SVector{2,Float64}
	Str::Float64
	function IPStateVars2D(::Type{Val{NTs}}) where {NTs}
		σ = SVector{3,Float64}[SVector{3,Float64}(0.,0.,0.) for i in 1:NTs]
		σ_eq = SVector{3,Float64}[SVector{3,Float64}(0.,0.,0.) for i in 1:NTs]
		εpl = SVector{3,Float64}[SVector{3,Float64}(0.,0.,0.) for i in 1:NTs]
		q = SVector{2,Float64}[SVector{2,Float64}(0.,0.) for i in 1:NTs]
		return new(σ, σ_eq, εpl, q, SVector{2,Float64}[], Float64[], zeros(SVector{4,Float64}), SVector{3,Float64}(0.,0.,0.), SVector{3,Float64}(0.,0.,0.), SVector{3,Float64}(0.,0.,0.),SVector{2,Float64}(0.,0.), zeros(SVector{3,Float64}), zeros(SVector{2,Float64}), 1.0)
	end
end
function saveHistory!(ipstate::IPStateVars2D, actt)
	ipstate.σ[actt] = ipstate.σtr
	ipstate.σ_eq[actt] = ipstate.σ_eq_tr
	ipstate.εpl[actt] = ipstate.εpltr
	ipstate.q[actt] = ipstate.qtr
	if !isempty(ipstate.qH)
		ipstate.qH[actt] = ipstate.qHtr
		ipstate.S[actt] = ipstate.Str
	end
	ipstate.σtr,ipstate.εpltr = zeros(SVector{3,Float64}),zeros(SVector{3,Float64})
	ipstate.qtr = zeros(SVector{2,Float64})
	return nothing
end

mutable struct ElementStateVars2D{NIPs}
	state::NTuple{NIPs, IPStateVars2D}
	function ElementStateVars2D(::Type{Val{NIPs}},::Type{Val{NTs}}) where {NIPs, NTs}
		return new{NIPs}(ntuple(i->IPStateVars2D(Val{NTs}), NIPs))
	end
end
σ_avg(state::ElementStateVars2D{NIPs}, actt::Int) where {NIPs} = ntuple(i->sum(ntuple(ip->state.state[ip].σ[actt][i], NIPs))/NIPs, 3)
σ_eq_avg(state::ElementStateVars2D{NIPs}, actt::Int) where {NIPs} = ntuple(i->sum(ntuple(ip->state.state[ip].σ_eq[actt][i], NIPs))/NIPs, 3)

S_avg(state::ElementStateVars2D{NIPs}, actt::Int) where {NIPs} = sum(ntuple(ip->state.state[ip].S[actt], NIPs))/NIPs

struct MatPars
	ϱ::Float64
	c_p::Float64
	α_Tx::Float64
	α_Ty::Float64
	α_Tz::Float64
	k_x::Float64
	k_y::Float64
	k_z::Float64
	E::Float64
	ν::Float64
	σy::Float64
	materialID::Int
	# hydraulics, see the constructor below
	k_Hx::Float64
	k_Hy::Float64
	S::Float64
	α_B::Float64
	β::Float64
	ϱ_w::Float64
	φ::Float64
	c_w::Float64
	λ_w::Float64
	β_wp::Float64
	β_wT::Float64
	p_w0::Float64
	T_w0::Float64
	vG_m::Float64
	vG_p::Float64
	S_res::Float64
	S_max::Float64
	kr_min::Float64
	χ_S::Float64
end
"""
    MatPars(ϱ, c_p, α_Tx, α_Ty, α_Tz, k_x, k_y, k_z, E, ν, σy, materialID; kwargs...)

Material parameters. `ϱ`, `c_p` (heat capacity) and `k_x`, `k_y` (thermal conductivity) belong to the saturated medium, see also [`porousMedium`](@ref).

Hydraulics and its couplings:
- `k_Hx`, `k_Hy`: permeability / dynamic viscosity of the fluid [m²/(Pa s)]
- `S`: storage coefficient at constant strain [1/Pa]
- `α_B`: Biot coefficient
- `β`: fluid volume expelled per volume and kelvin at constant strain and pressure [1/K]
- `ϱ_w`: density of the fluid

Variable density of the fluid, `ϱ_w*(1 + β_wp*(p-p_w0) - β_wT*(T-T_w0))`:
- `β_wp`, `β_wT`: compressibility [1/Pa] and thermal expansion [1/K]. Their effect on the storage is added to `S` and `β`.
- `p_w0`, `T_w0`: pressure and temperature belonging to `ϱ_w`

Unsaturated flow (Richards), van Genuchten and Mualem:
- `vG_m`, `vG_p`: exponent m (n = 1/(1-m)) and pressure scale [Pa]. `vG_m = 0`: always saturated
- `S_res`, `S_max`, `kr_min`: residual and maximum saturation, smallest relative permeability
- `χ_S`: Bishop's parameter `χ = S^χ_S`, `Inf` = suction does not act on the mechanics

Pores, necessary for unsaturated flow or a variable density:
- `φ`: porosity
- `c_w`, `λ_w`: specific heat capacity and thermal conductivity of the fluid. `c_w > 0` adds the advective heat transport
"""
function MatPars(ϱ, c_p, α_Tx, α_Ty, α_Tz, k_x, k_y, k_z, E, ν, σy, materialID; k_Hx=0.0, k_Hy=k_Hx, S=0.0, α_B=1.0, β=0.0, ϱ_w=1000.0,
	φ=0.0, c_w=0.0, λ_w=0.0, β_wp=0.0, β_wT=0.0, p_w0=0.0, T_w0=0.0, vG_m=0.0, vG_p=1.0, S_res=0.0, S_max=1.0, kr_min=1e-25, χ_S=1.0)
	@assert 0.0 <= vG_m < 1.0 "vG_m has to be in [0,1)"
	@assert vG_m == 0.0 || φ > 0.0 "unsaturated flow requires the porosity φ"
	return MatPars(ϱ, c_p, α_Tx, α_Ty, α_Tz, k_x, k_y, k_z, E, ν, σy, materialID, k_Hx, k_Hy, S, α_B, β, ϱ_w,
		φ, c_w, λ_w, β_wp, β_wT, p_w0, T_w0, vG_m, vG_p, S_res, S_max, kr_min, χ_S)
end

"""
    porousMedium(; ϱ_s, c_s, λ_s, α_T, E, ν, φ, k, μ, α_B, ϱ_w, c_w=0.0, λ_w=0.0, σy=Inf, materialID=0, kwargs...)

Isotropic porous medium from the properties of solid (`_s`) and fluid (`_w`). `k` is the permeability [m²], `μ` the viscosity.
Porosity mixing for density, heat capacity and thermal conductivity. The compressibility of the solid grains follows
from the Biot coefficient. The remaining keywords are those of [`MatPars`](@ref).
"""
function porousMedium(; ϱ_s, c_s, λ_s, α_T, E, ν, φ, k, μ, α_B, ϱ_w, c_w=0.0, λ_w=0.0, σy=Inf, materialID=0, kwargs...)
	@assert α_B >= φ "the Biot coefficient must not be smaller than the porosity"
	ϱ = (1-φ)*ϱ_s + φ*ϱ_w
	c_p = ((1-φ)*ϱ_s*c_s + φ*ϱ_w*c_w)/ϱ
	λ = (1-φ)*λ_s + φ*λ_w
	K = E/(3*(1-2*ν))
	return MatPars(ϱ, c_p, α_T, α_T, α_T, λ, λ, λ, E, ν, σy, materialID; k_Hx=k/μ, S=(α_B-φ)*(1-α_B)/K, α_B=α_B, β=(α_B-φ)*3*α_T,
		ϱ_w=ϱ_w, φ=φ, c_w=c_w, λ_w=λ_w, kwargs...)
end

struct Line{DIM, NNODES, NIPs, DIMtimesNNodes} <: GenericElement{DIM, NNODES, NIPs, DIMtimesNNodes}
	nodes::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}
	inds::SVector{NNODES,Int}
	#state::ElementStateVars2D{NIPs}
	#matpars::MatPars
end
struct Tri{DIM, NNODES, NIPs, DIMtimesNNodes} <: ContinuumElement{DIM, NNODES, NIPs, DIMtimesNNodes}
	nodes::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}
	inds::SVector{NNODES,Int}
	state::ElementStateVars2D{NIPs}
	matpars::MatPars
end

_NIPs(el::Line{DIM, NNODES, NIPs, DIMtimesNNodes}) where {DIM, NNODES, NIPs, DIMtimesNNodes} = NIPs
_NIPs(el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}) where {DIM, NNODES, NIPs, DIMtimesNNodes} = NIPs
dim(el::Tri) = 2
nnodes(el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}) where {DIM, NNODES, NIPs, DIMtimesNNodes} = NNODES
σ_avg(el::C, actt::Int) where {C<:GenericElement} = σ_avg(el.state, actt)
σ_eq_avg(el::C, actt::Int) where {C<:GenericElement} = σ_eq_avg(el.state, actt)
S_avg(el::C, actt::Int) where {C<:GenericElement} = S_avg(el.state, actt)
RefEl(::Type{Tri{DIM, 3, NIPs, DIMtimesNNodes}}) where {DIM, NIPs, DIMtimesNNodes} = Tri3Ref()
RefEl(::Type{Tri{DIM, 6, NIPs, DIMtimesNNodes}}) where {DIM, NIPs, DIMtimesNNodes} = Tri6Ref()
RefEl(::Type{Tri{DIM, 10, NIPs, DIMtimesNNodes}}) where {DIM, NIPs, DIMtimesNNodes} = Tri10Ref()
RefEl(::Type{Line{DIM, 2, NIPs, DIMtimesNNodes}}) where {DIM, NIPs, DIMtimesNNodes} = Line2Ref()
RefEl(::Type{Line{DIM, 3, NIPs, DIMtimesNNodes}}) where {DIM, NIPs, DIMtimesNNodes} = Line3Ref()
RefEl(::Type{Line{DIM, 4, NIPs, DIMtimesNNodes}}) where {DIM, NIPs, DIMtimesNNodes} = Line4Ref()
RefEl(::Type{Nothing}) = Line2Ref()

function Line(nodes::SMatrix{DIM,NNODES,Float64,DIMtimesNNodes}, inds, ::Type{Val{NIPs}}) where {DIM,NNODES,DIMtimesNNodes,NIPs}
	return Line{DIM,NNODES,NIPs,DIMtimesNNodes}(nodes, inds)
end

function Tri3(nodes, inds, state::ElementStateVars2D, matpars, ::Type{Val{NIPs}}) where {NIPs} 
	return Tri{2,3,NIPs,6}(nodes, inds, state, matpars)
end
function Tri6(nodes, inds, state::ElementStateVars2D, matpars, ::Type{Val{NIPs}}) where {NIPs}
	return Tri{2,6,NIPs,12}(nodes, inds, state, matpars)
end
function Tri10(nodes, inds, state::ElementStateVars2D, matpars, ::Type{Val{NIPs}}) where {NIPs}
	return Tri{2,10,NIPs,20}(nodes, inds, state, matpars)
end

function saveHistory!(el::C, actt) where {C<:GenericElement}
	foreach(ipstate->saveHistory!(ipstate,actt), el.state.state)
	return nothing
end

include("./Elements/matrices.jl")
include("./Elements/elementstiffness.jl")
include("./Elements/elementstiffnessT.jl")
include("./Elements/fluid.jl")
include("./Elements/processes.jl")

function initStates!(::Type{LinearElasticity}, state::IPStateVars2D)
	fill!(state.εpl,zeros(SVector{3,Float64}))
	fill!(state.σ,zeros(SVector{3,Float64}))
	fill!(state.σ_eq,zeros(SVector{3,Float64}))
	state.σtr,state.σ_eq_tr,state.εpltr = zeros(SVector{3,Float64}),zeros(SVector{3,Float64}),zeros(SVector{3,Float64})
	return nothing
end

function initStates!(::Type{HeatConduction}, state::IPStateVars2D)
	fill!(state.q,zeros(SVector{2,Float64}))
	state.qtr,state.MΔTtr = zeros(SVector{2,Float64}),zeros(SVector{3,Float64})
	return nothing
end

function initStates!(::Type{HydraulicFlow}, state::IPStateVars2D)
	resize!(state.qH, length(state.σ))
	fill!(state.qH,zeros(SVector{2,Float64}))
	resize!(state.S, length(state.σ))
	fill!(state.S,1.0)
	state.qHtr,state.Str = zeros(SVector{2,Float64}),1.0
	return nothing
end

# Set the initial stress σ0(x) = (σ11, σ22, σ33, σ12) at all integration points
function initStress!(el::Tri, shapeFuns, σ0::Function)
	for (𝐍,state) in zip(shapeFuns.𝐍s, el.state.state)
		state.σ0 = σ0(el.nodes*𝐍)
	end
	return nothing
end

function initStates!(::Type{LinearElasticity}, el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	foreach(ipstate->initStates!(LinearElasticity, ipstate), el.state.state)
	return nothing
end

function initStates!(::Type{HeatConduction}, el::Tri{DIM, NNODES, NIPs, DIMtimesNNodes}) where {DIM, NNODES, NIPs, DIMtimesNNodes}
	foreach(ipstate->initStates!(HeatConduction, ipstate), el.state.state)
	return nothing
end

function initStates!(::Type{HydraulicFlow}, el::Tri)
	foreach(ipstate->initStates!(HydraulicFlow, ipstate), el.state.state)
	return nothing
end

include("./Elements/globaltolocal.jl")

end #module Elements

