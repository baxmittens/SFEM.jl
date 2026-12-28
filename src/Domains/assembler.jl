using SparseArrays

# Position of each element matrix entry in the nonzeros of Kglob. The row indices are sorted within
# each column, so a binary search in the column is sufficient.
function build_index_mapping!(dom::Domain)
    build_index_mapping!(dom.mma.idxmap, dom.mma.I, dom.mma.J, first(dom.mma.Kglob))
    return nothing
end
function build_index_mapping!(idxmap::Vector{Int}, I::Vector{Int}, J::Vector{Int}, A::SparseMatrixCSC)
    colptr, rowval = A.colptr, A.rowval
    @threads for k in eachindex(idxmap)
        @inbounds col = J[k]
        @inbounds idxmap[k] = searchsortedfirst(rowval, I[k], colptr[col], colptr[col+1]-1, Base.Order.Forward)
    end
    return nothing
end

@generated function _dofmap(::Type{Val{DIM}}, ::Type{Val{NNODES2}}, dofmap, elinds) where {DIM,NNODES2}
    @assert isapprox(round(NNODES2/DIM), NNODES2/DIM)
    NNODES = round(Int, NNODES2/DIM)
    tup = flatten_tuple(ntuple(node->ntuple(dim->(dim,node),DIM),NNODES))
    exprs = Vector{Expr}()
    for t in tup
        push!(exprs, :(dofmap[$(t[1]),elinds[$(t[2])]]))
    end 
    return quote
        c = $(Expr(:tuple, exprs...))
        return SVector{$NNODES2,Int}(c)
    end
end

# Rows and columns of all entries of the element matrices. The blocks are stored in the order of coupledPairs,
# ranges contains the element dofs of each process.
function buildIJ!(mma::DomainMalloc, pairs, ranges)
    I, J, eldofs = mma.I, mma.J, mma.eldofs
    @threads for e in axes(eldofs,2)
        k = (e-1)*mma.nnz_el
        for (i,j) in pairs, b in ranges[j], a in ranges[i]
            k += 1
            I[k] = eldofs[a,e]
            J[k] = eldofs[b,e]
        end
    end
    return nothing
end

function assembleForces!(F::Vector{Float64}, eldofs::Matrix{Int}, elF::Matrix{Float64})
    @inbounds for k in eachindex(eldofs)
        F[eldofs[k]] += elF[k]
    end
    return nothing
end

function assembleNeumann!(F::Vector{Float64}, pdom::ProcessDomain{P}, λ::Float64) where {P}
    return assembleNeumann!(F, pdom.dofmap, pdom.els_neumann, pdom.mma.elFn, Val{ndofsNode(P)}, λ)
end
function assembleNeumann!(F::Vector{Float64}, dofmap::Matrix{Int}, els::Vector{T}, elFn::Vector{SVector{M,Float64}}, ::Type{Val{DIM}}, λ::Float64) where {T,M,DIM}
    for i in eachindex(els)
        eldofs = _dofmap(Val{DIM}, Val{M}, dofmap, els[i].inds)
        @inbounds F[eldofs] .+= λ*elFn[i]
    end
    return nothing
end

function assemble!(dom::Domain)
    mma = dom.mma
    fill!(mma.F, 0.0)
    assembleForces!(mma.F, mma.eldofs, mma.elF)
    foreach(pdom->assembleNeumann!(mma.F, pdom, dom.λ_neumann), dom.processes)
    if isempty(mma.Kglob)
        push!(mma.Kglob, SparseArrays.sparse!(mma.I, mma.J, mma.V, dom.ndofs, dom.ndofs, +, mma.klasttouch, mma.csrrowptr, mma.csrcolval, mma.csrnzval, mma.csccolptr, mma.Iptr, mma.Vptr))
        @info "Build index mapping"
        @time build_index_mapping!(dom)
    else
        nzval, idxmap, V = first(mma.Kglob).nzval, mma.idxmap, mma.V
        fill!(nzval, 0.0)
        @inbounds for k in eachindex(idxmap)
            nzval[idxmap[k]] += V[k]
        end
    end
    return first(mma.Kglob)
end

function assembleMass!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, els::Vector{T}, elMats::Vector{SMatrix{N, N, Float64, NN}}, ndofs) where {N,NN,T<:Tri}
    #k = 1
    nels = length(els)
    @threads for i in 1:nels
        @inbounds el = els[i]
        @inbounds Me  = elMats[i]
        k = (i-1)*NN + 1 
        @inbounds for b in 1:N
            for a in 1:N
                I[k] = el.inds[a]
                J[k] = el.inds[b]
                V[k] = Me[a, b]
                k += 1
            end
        end
    end
    return sparse(I, J, V, ndofs, ndofs)
end

# A[inds,:] .+= Ael without temporary matrices
function addRows!(A::Matrix{Float64}, inds, Ael::SMatrix{N,M,Float64}) where {N,M}
    @inbounds for j in 1:M, i in 1:N
        A[inds[i],j] += Ael[i,j]
    end
    return nothing
end

function assemblePost!(σ::Matrix{Float64}, σ_eq::Matrix{Float64}, εpl::Matrix{Float64}, els::Vector{T}, elMats::Vector{Tuple{SMatrix{N, M, Float64, NM}, SMatrix{N, M, Float64, NM}, SMatrix{N, M, Float64, NM}}}, ndofs) where {N,M,NM,T<:Tri}
    k = 1
    nels = length(els)
    fill!(σ,0.0)
    fill!(σ_eq,0.0)
    fill!(εpl,0.0)
    @inbounds for (i,el) in enumerate(els)
        addRows!(σ, el.inds, elMats[i][1])
        addRows!(σ_eq, el.inds, elMats[i][2])
        addRows!(εpl, el.inds, elMats[i][3])
    end
    return nothing
end
function assemblePostT!(q::Matrix{Float64}, els::Vector{T}, elMats::Vector{SMatrix{N, M, Float64, NM}}, ndofs) where {N,M,NM,T<:Tri}
    k = 1
    nels = length(els)
    fill!(q,0.0)
    @inbounds for (i,el) in enumerate(els)
        addRows!(q, el.inds, elMats[i])
    end
    return nothing
end

# A[rows,cols] with the position of each entry in the nonzeros of A. rows has to be sorted.
function subMatrix(A::SparseMatrixCSC, rows::Vector{Int}, cols::Vector{Int})
    @assert issorted(rows)
    newrow = zeros(Int, size(A,1))
    newrow[rows] .= eachindex(rows)
    colptr, rowval, inds = ones(Int, length(cols)+1), Int[], Int[]
    for (j,col) in enumerate(cols)
        for k in nzrange(A, col)
            row = newrow[A.rowval[k]]
            if row > 0
                push!(rowval, row)
                push!(inds, k)
            end
        end
        colptr[j+1] = length(rowval)+1
    end
    return SubMatrix(SparseMatrixCSC(length(rows), length(cols), colptr, rowval, A.nzval[inds]), inds)
end

# Copy the current values of A
function update!(sub::SubMatrix, A::SparseMatrixCSC)
    nzval, inds, vals = sub.K.nzval, sub.inds, A.nzval
    @threads for k in eachindex(inds)
        @inbounds nzval[k] = vals[inds[k]]
    end
    return sub.K
end
