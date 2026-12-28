module Setup

using StaticArrays
import ..MeshReader: GmshMesh
import ..Elements: Tri, Line, MatPars, ElementStateVars2D, ndofsNode
import ..Domains: ProcessDomain
import ...SFEM: Process

# Local node numbers of the three edges of a triangle
edges(::Type{Val{3}}) = (SVector{2,Int}(1,2), SVector{2,Int}(2,3), SVector{2,Int}(3,1))
edges(::Type{Val{6}}) = (SVector{3,Int}(1,4,2), SVector{3,Int}(2,5,3), SVector{3,Int}(3,6,1))
edges(::Type{Val{10}}) = (SVector{4,Int}(1,4,5,2), SVector{4,Int}(2,6,7,3), SVector{4,Int}(3,8,9,1))

# Default number of integration points for elements with nnodes nodes
defaultNips(nnodes) = Dict(3=>4, 6=>7, 10=>13)[nnodes]
defaultNipsNeumann(nnodes) = Dict(3=>2, 6=>4, 10=>6)[nnodes]

"""
    ndofs(process)

Number of unknowns of a process, for the keyword `dofoffset` of [`createProcess`](@ref).
"""
ndofs(pdom::ProcessDomain) = length(pdom.dofmap)

"""
    nodesAt(nodes, dir, val; atol=1e-9)

Indices of all nodes with coordinate `val` in direction `dir` (1 = x, 2 = y).
"""
nodesAt(nodes, dir, val; atol=1e-9) = findall(x->isapprox(x,val,atol=atol), view(nodes,:,dir))

"""
    nodesAt(mesh, boundary)

Indices of all nodes on the Physical Curve with the given name, or on several of them. End points are included.
"""
nodesAt(mesh::GmshMesh, boundary::Union{String,Vector{String}}) = sort(unique(reduce(vcat, boundaryLines(mesh, boundary))))

# Line elements (Gmsh node numbering) on the Physical Curve with the given name, or on several of them
boundaryLines(mesh::GmshMesh, boundary::Vector{String}) = reduce(vcat, [boundaryLines(mesh, name) for name in boundary])
function boundaryLines(mesh::GmshMesh, name::String)
	if !haskey(mesh.boundaries, name)
		error("The mesh has no Physical Curve \"$name\". Available: $(join(sort(collect(keys(mesh.boundaries))), ", "))")
	end
	return mesh.boundaries[name]
end

"""
    createStates(mesh, nts; nips)

State variables for each integration point and time step. All processes of a domain share them, thus use
the mesh with the highest order here.
"""
createStates(mesh::GmshMesh, nts::Int; nips=defaultNips(length(mesh.connectivity[1]))) = createStates(mesh, Val{nips}, Val{nts})
createStates(mesh::GmshMesh, ::Type{Val{NIPs}}, ::Type{Val{NTs}}) where {NIPs,NTs} = [ElementStateVars2D(Val{NIPs},Val{NTs}) for _ in mesh.connectivity]

# matpars is either one set of parameters or a Dict physical group => parameters
_matpars(matpars::MatPars, matid) = matpars
_matpars(matpars::Dict{Int,MatPars}, matid) = matpars[matid]

function createElements(mesh::GmshMesh, states::Vector{ElementStateVars2D{NIPs}}, matpars) where {NIPs}
	return createElements(mesh, states, matpars, Val{length(mesh.connectivity[1])})
end
function createElements(mesh::GmshMesh, states::Vector{ElementStateVars2D{NIPs}}, matpars, ::Type{Val{NNODES}}) where {NIPs,NNODES}
	ElType = Tri{2,NNODES,NIPs,2*NNODES}
	return ElType[ElType(mesh.nodes[inds,1:2]', inds, state, _matpars(matpars,matid)) for (inds,state,matid) in zip(mesh.connectivity,states,mesh.elemPhysNums)]
end

# Line elements on all element edges whose nodes fulfill boundary(x)
function createLineElements(mesh::GmshMesh, boundary::Function, nips::Int)
	lines = edges(Val{length(mesh.connectivity[1])})
	return createLineElements(mesh, boundary, lines, Val{nips})
end
function createLineElements(mesh::GmshMesh, boundary::Function, lines::NTuple{3,SVector{N,Int}}, ::Type{Val{NIPs}}) where {N,NIPs}
	onboundary = map(boundary, eachrow(mesh.nodes))
	els = Line{2,N,NIPs,2*N}[]
	for elinds in mesh.connectivity
		for line in lines
			inds = SVector{N,Int}(elinds[line])
			if all(i->onboundary[i], inds)
				push!(els, Line(SMatrix{2,N,Float64,2*N}(mesh.nodes[inds,1:2]'), inds, Val{NIPs}))
			end
		end
	end
	return els
end

# Line elements on the Physical Curve with the given name, or on several of them.
# Gmsh numbers the end nodes of a line first, SFEM numbers the nodes along the line.
gmshLine(::Type{Val{2}}) = SVector{2,Int}(1,2)
gmshLine(::Type{Val{3}}) = SVector{3,Int}(1,3,2)
gmshLine(::Type{Val{4}}) = SVector{4,Int}(1,3,4,2)
function createLineElements(mesh::GmshMesh, boundary::Union{String,Vector{String}}, nips::Int)
	lines = boundaryLines(mesh, boundary)
	nnodes = length(first(edges(Val{length(mesh.connectivity[1])})))
	return createLineElements(mesh, lines, Val{nnodes}, Val{nips})
end
function createLineElements(mesh::GmshMesh, lines::Vector{Vector{Int}}, ::Type{Val{N}}, ::Type{Val{NIPs}}) where {N,NIPs}
	els = Line{2,N,NIPs,2*N}[]
	for line in lines
		inds = SVector{N,Int}(line[gmshLine(Val{N})])
		push!(els, Line(SMatrix{2,N,Float64,2*N}(mesh.nodes[inds,1:2]'), inds, Val{NIPs}))
	end
	return els
end

"""
    createProcess(P, mesh, states, matpars, nts; dofoffset=0, boundary=nothing, fun_neumann=nothing, nips_neumann)

Create the process `P` (`LinearElasticity`, `HeatConduction` or `HydraulicFlow`) on a mesh. The dofs are numbered node by
node, starting after `dofoffset`. With several processes in one [`Domain`](@ref SFEM.Domains.Domain), `dofoffset` is the number of dofs of the
processes before this one. `matpars` is either one set of parameters or a `Dict` physical group => parameters.

The Neumann condition `fun_neumann(x, actt)` acts on `boundary`, which is the name of a Physical Curve of the mesh,
a vector of names, or a function. In the latter case, it acts on all edges whose nodes fulfill `boundary(x)`.
"""
function createProcess(::Type{P}, mesh::GmshMesh, states, matpars, nts::Int; dofoffset::Int=0, boundary=nothing, fun_neumann=nothing, 
	nips_neumann=defaultNipsNeumann(length(mesh.connectivity[1]))) where {P<:Process}
	@assert length(states) == length(mesh.connectivity) "Meshes must be nested!"
	els = createElements(mesh, states, matpars)
	n = ndofsNode(P)
	nnodes = size(mesh.nodes,1)
	dofmap = collect(reshape(dofoffset+1:dofoffset+n*nnodes,n,:))
	if isnothing(boundary)
		return ProcessDomain(P, mesh.nodes, mesh.connectivity, els, dofmap, nts, Val{n}, Nothing)
	end
	@assert !isnothing(fun_neumann) "boundary requires fun_neumann"
	els_neumann = createLineElements(mesh, boundary, nips_neumann)
	@assert !isempty(els_neumann) "no element edges found on the Neumann boundary"
	return ProcessDomain(P, mesh.nodes, mesh.connectivity, els, dofmap, nts, Val{n}, eltype(els_neumann), els_neumann=els_neumann, fun_neumann=fun_neumann)
end

end #module Setup
