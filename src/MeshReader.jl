module MeshReader

using MshReader

"""
    GmshMesh(path)
    GmshMesh(nodes, connectivity, elemPhysNums; boundaries)

Mesh of triangles with 3, 6 or 10 nodes, from a file of Gmsh (MSH 4.1) or from other sources. The nodes of an element are
numbered as in Gmsh: corners, nodes on the edges, interior nodes. `boundaries` contains the line elements of each named
boundary, their end nodes come first.
"""
struct GmshMesh
	nodes::Matrix{Float64}
	connectivity::Vector{Vector{Int}} # triangles
	connectivity_boundary::Vector{Vector{Int}} # line elements, if the file contains any
	physicalNames::Vector{String}
	elemPhysNums::Vector{Int} # number of the physical group of each triangle
	boundaries::Dict{String,Vector{Vector{Int}}} # line elements of each named Physical Curve
	function GmshMesh(path::String)
		nodesCoordMat, connectivity, physicalNames, elemPhysNums = MshFileReader(path)
		# Triangles always have more nodes than the points and lines of the same mesh. Do not select them by the
		# names of the physical groups, since these differ from mesh to mesh.
		nnodes = map(length, connectivity)
		nnodes_tri = maximum(nnodes)
		@assert nnodes_tri in (3,6,10) "$path: expected a mesh of Tri3, Tri6 or Tri10 elements"
		inds_tri = findall(nnodes .== nnodes_tri)
		inds_line = findall(1 .< nnodes .< nnodes_tri)
		boundaries = Dict{String,Vector{Vector{Int}}}()
		for (num,name) in physicalCurves(path)
			boundaries[name] = connectivity[filter(i->elemPhysNums[i]==num, inds_line)]
		end
		return new(nodesCoordMat, connectivity[inds_tri], connectivity[inds_line], physicalNames, elemPhysNums[inds_tri], boundaries)
	end
	# Mesh from other sources. The nodes of an element are numbered as in Gmsh: corners, nodes on the edges, interior nodes.
	# boundaries contains the line elements of each named boundary, their end nodes come first.
	function GmshMesh(nodes::Matrix{Float64}, connectivity::Vector{Vector{Int}}, elemPhysNums::Vector{Int}=zeros(Int,length(connectivity)); 
		boundaries::Dict{String,Vector{Vector{Int}}}=Dict{String,Vector{Vector{Int}}}())
		@assert all(c->length(c) in (3,6,10), connectivity) "expected a mesh of Tri3, Tri6 or Tri10 elements"
		return new(nodes, connectivity, reduce(vcat, values(boundaries), init=Vector{Int}[]), collect(keys(boundaries)), elemPhysNums, boundaries)
	end
end

"""
    cornerMesh(mesh)

Mesh of Tri3 elements with the corner nodes of a mesh of higher order, for nested meshes.
"""
function cornerMesh(mesh::GmshMesh)
	inds = sort(unique(reduce(vcat, [c[1:3] for c in mesh.connectivity])))
	num = zeros(Int, size(mesh.nodes,1))
	num[inds] .= eachindex(inds)
	boundaries = Dict{String,Vector{Vector{Int}}}(name=>[num[l[1:2]] for l in lines] for (name,lines) in mesh.boundaries)
	return GmshMesh(mesh.nodes[inds,:], [num[c[1:3]] for c in mesh.connectivity], mesh.elemPhysNums, boundaries=boundaries)
end

# Number => name of all physical curves. MshFileReader returns the names without their numbers.
function physicalCurves(path::String)
	curves = Dict{Int,String}()
	open(path) do io
		readuntil(io, "\$PhysicalNames\n")
		for _ in 1:parse(Int, readline(io))
			dim,num,name = split(readline(io), limit=3)
			if dim == "1"
				curves[parse(Int,num)] = strip(name, [' ','"'])
			end
		end
	end
	return curves
end

end #module MeshReader
