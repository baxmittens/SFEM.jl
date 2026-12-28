
struct ProcessDomainMalloc{ENNODES1,ENNODES2,ENNODESSQ}
	Im::Vector{Int}
	Jm::Vector{Int}
	Vm::Vector{Float64}
	σ::Matrix{Float64}
	σ_eq::Matrix{Float64}
	εpl::Matrix{Float64}
	q::Matrix{Float64}
	elMMats::Vector{SMatrix{ENNODES1,ENNODES1,Float64,ENNODESSQ}}
	elFn::Vector{SVector{ENNODES2,Float64}}
	function ProcessDomainMalloc(nels, ::Type{Val{ennodes}}, nnodes, nels_neumann, ::Type{Val{ennodes_neumann}}) where {ennodes, ennodes_neumann}
		nnz_total_mass = nels * ennodes^2
		Im = Vector{Int}(undef, nnz_total_mass)
		Jm = Vector{Int}(undef, nnz_total_mass)
		Vm = Vector{Float64}(undef, nnz_total_mass)
		σ = zeros(Float64, nnodes, 3)
		σ_eq = zeros(Float64, nnodes, 3)
		εpl = zeros(Float64, nnodes, 3)
		q = zeros(Float64, nnodes, 2)
		elMMats = Vector{SMatrix{ennodes,ennodes,Float64,ennodes*ennodes}}(undef, nels)
		elFn = Vector{SVector{ennodes_neumann,Float64}}(undef, nels_neumann)
		return new{ennodes,ennodes_neumann,ennodes*ennodes}(Im,Jm,Vm,σ,σ_eq,εpl,q,elMMats,elFn)
	end
end

# Submatrix K of the global matrix and the position of its nonzeros in those of the global matrix. The structure stays the
# same in all iterations, thus only the values have to be copied, see subMatrix and update! in assembler.jl
struct SubMatrix
	K::SparseMatrixCSC{Float64, Int64}
	inds::Vector{Int}
end

struct DomainMalloc
	U::Vector{Float64}
	ΔU::Vector{Float64}
	Uprev::Vector{Float64} # last converged step
	Uref::Vector{Float64} # reference state, see initialState!
	Ueq::Vector{Float64} # result of equilibrium!, empty if it was not called
	F::Vector{Float64}
	Ftmp::Vector{Float64}
	# Entries of all element matrices in one vector (nnz_el entries per element), their rows and columns
	I::Vector{Int}
	J::Vector{Int}
	V::Vector{Float64}
	klasttouch::Vector{Int}
	csrrowptr::Vector{Int}
	csrcolval::Vector{Int}
	csrnzval::Vector{Float64}
	csccolptr::Vector{Int}
	Iptr::Vector{Int}
	Vptr::Vector{Float64}
	nnz_el::Int
	eldofs::Matrix{Int} # global dofs of each element, process by process
	elF::Matrix{Float64} # out-of-balance forces of each element
	elFref::Matrix{Float64} # for each process and element the sum of squares of internal and external forces
	Kglob::Vector{SparseMatrixCSC{Float64, Int64}}
	idxmap::Vector{Int}
	luKglob::Vector{SparseArrays.UMFPACK.UmfpackLU{Float64, Int64}}
	Ksub::Vector{SubMatrix} # rows of the free dofs: columns of the free and of the prescribed dofs
	function DomainMalloc(nprocesses, ndofs, eldofs, nnz_el)
		nels = size(eldofs,2)
		nnz_total = nels * nnz_el
		return new(zeros(ndofs), zeros(ndofs), zeros(ndofs), zeros(ndofs), Float64[], zeros(ndofs), Float64[],
			Vector{Int}(undef, nnz_total), Vector{Int}(undef, nnz_total), Vector{Float64}(undef, nnz_total),
			Vector{Int}(undef, ndofs), Vector{Int}(undef, ndofs+1), Vector{Int}(undef, nnz_total), Vector{Float64}(undef, nnz_total),
			Vector{Int}(undef, ndofs+1), Vector{Int}(undef, nnz_total), Vector{Float64}(undef, nnz_total),
			nnz_el, eldofs, zeros(size(eldofs)), zeros(nprocesses, nels),
			SparseMatrixCSC{Float64, Int64}[], Vector{Int}(undef, nnz_total), SparseArrays.UMFPACK.UmfpackLU{Float64, Int64}[], SubMatrix[])
	end
end

mutable struct PostDataTS
	pdat::Dict{Symbol, Matrix{Float64}}
	PostDataTS(::Type{LinearElasticity}, nnodes, nels) = new(Dict{Symbol, Matrix{Float64}}(
		:U=>zeros(Float64, nnodes, 2),  
		:σ=>zeros(Float64, nnodes, 3), 
		:εpl=>zeros(Float64, nnodes, 3), 
		:σ_avg=>zeros(Float64, nels, 3),
		:σ_eq_avg=>zeros(Float64, nels, 3),
		:σ_eq=>zeros(Float64, nnodes, 3)
		))
	PostDataTS(::Type{HeatConduction}, nnodes, nels) = new(Dict{Symbol, Matrix{Float64}}(
		:ΔT=>zeros(Float64, nnodes, 1),
		:q=>zeros(Float64, nnodes, 2)
		))
	PostDataTS(::Type{HydraulicFlow}, nnodes, nels) = new(Dict{Symbol, Matrix{Float64}}(
		:p=>zeros(Float64, nnodes, 1),
		:S_avg=>ones(Float64, nels, 1),
		:qH=>zeros(Float64, nnodes, 2)
		))
end

mutable struct PostData
	timesteps::Vector{PostDataTS}
	PostData(::Type{T}, nnodes, nts, nels) where {T<:Process} = new(PostDataTS[PostDataTS(T, nnodes, nels) for _ in 1:nts])
end