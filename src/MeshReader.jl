module MeshReader

using MshReader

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
