module Setup

using StaticArrays
import ..MeshReader: GmshMesh
import ..Elements: Tri, Line, MatPars, ElementStateVars2D
import ..Domains: ProcessDomain
import ...SFEM: Process, LinearElasticity, HeatConduction

# Local node numbers of the three edges of a triangle
edges(::Type{Val{3}}) = (SVector{2,Int}(1,2), SVector{2,Int}(2,3), SVector{2,Int}(3,1))
edges(::Type{Val{6}}) = (SVector{3,Int}(1,4,2), SVector{3,Int}(2,5,3), SVector{3,Int}(3,6,1))
edges(::Type{Val{10}}) = (SVector{4,Int}(1,4,5,2), SVector{4,Int}(2,6,7,3), SVector{4,Int}(3,8,9,1))

# Default number of integration points for elements with nnodes nodes
defaultNips(nnodes) = Dict(3=>4, 6=>7, 10=>13)[nnodes]
defaultNipsNeumann(nnodes) = Dict(3=>2, 6=>4, 10=>6)[nnodes]

# Degrees of freedom per node
ndofsNode(::Type{LinearElasticity}) = 2
ndofsNode(::Type{HeatConduction}) = 1

ndofs(pdom::ProcessDomain) = length(pdom.dofmap)

# Indices of all nodes with coordinate val in direction dir (1 = x, 2 = y)
nodesAt(nodes, dir, val; atol=1e-9) = findall(x->isapprox(x,val,atol=atol), view(nodes,:,dir))

# State variables for each integration point and time step. All processes of a domain share them, thus use
# the mesh with the highest order here.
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

# Create the ProcessDomain for process P on a mesh. The dofs are numbered node by node, starting after dofoffset.
# With several processes in one Domain, dofoffset is the number of dofs of the processes before this one.
# The Neumann condition fun_neumann(x, actt) acts on all edges whose nodes fulfill boundary(x).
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
	els_neumann = createLineElements(mesh, boundary, nips_neumann)
	@assert !isempty(els_neumann) "no element edges found on the Neumann boundary"
	return ProcessDomain(P, mesh.nodes, mesh.connectivity, els, dofmap, nts, Val{n}, eltype(els_neumann), els_neumann=els_neumann, fun_neumann=fun_neumann)
end

end #module Setup
