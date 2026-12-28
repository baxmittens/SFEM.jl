# Meshes from VTU files, as they are used by OGS. Needs VTUFileHandler.
import VTUFileHandler

# Mesh of triangles from a vtu file. The physical number of the elements is the cell field MaterialIDs. 
# boundaries: name => vtu file with the line elements of this boundary. Its point field bulk_node_ids contains the node 
# numbers (starting with 0) in the mesh. Instead of a file, a function can be given: name => (x->Bool) selects all 
# edges whose nodes fulfill it.
function vtuMesh(path::String; boundaries=Dict{String,String}())
	v = VTUFileHandler.VTUFile(path, fields=:all)
	nodes = Matrix{Float64}(transpose(VTUFileHandler.points(v)))
	connectivity = [Vector{Int}(c) for c in VTUFileHandler.cells(v)]
	matids = Vector{Int}(vec(VTUFileHandler.celldata(v, "MaterialIDs")))
	return GmshMesh(nodes, connectivity, matids, boundaries=Dict{String,Vector{Vector{Int}}}(name=>vtuLines(bound, nodes, connectivity) for (name,bound) in boundaries))
end

vtuLines(path::String, nodes, connectivity) = vtuLines(path)
function vtuLines(path::String)
	v = VTUFileHandler.VTUFile(path, fields=:all)
	ids = Int.(vec(VTUFileHandler.pointdata(v, "bulk_node_ids"))) .+ 1
	return [ids[c] for c in VTUFileHandler.cells(v)]
end

function vtuLines(boundary::Function, nodes, connectivity)
	onboundary = map(boundary, eachrow(nodes))
	lines = Vector{Int}[]
	for c in connectivity, (a,b) in ((1,2),(2,3),(3,1))
		if onboundary[c[a]] && onboundary[c[b]]
			# end nodes first. Tri6: nodes 4,5,6 are on the edges 12,23,31
			push!(lines, length(c) == 3 ? [c[a],c[b]] : [c[a],c[b],c[3+a]])
		end
	end
	return lines
end

# Write results on a mesh of Tri3 or Tri6 elements to a vtu file, e.g. for ParaView. pointdata and celldata contain pairs 
# name => values with one row per node or element.
import Base64
function writeVTU(path::String, mesh::GmshMesh; pointdata=(), celldata=())
	nn = length(mesh.connectivity[1])
	@assert nn in (3,6) "only Tri3 and Tri6 elements"
	nnodes,nels = size(mesh.nodes,1),length(mesh.connectivity)
	function array(io, name, values::AbstractVecOrMat{T}) where {T}
		bytes = reinterpret(UInt8, vec(permutedims(values))) # component by component of each node
		println(io, "<DataArray type=\"$T\" Name=\"$name\" NumberOfComponents=\"$(size(values,2))\" format=\"binary\">")
		println(io, Base64.base64encode(vcat(reinterpret(UInt8, [UInt64(length(bytes))]), bytes)), "\n</DataArray>")
	end
	function section(io, tag, fields, n)
		println(io, "<$tag>")
		for (name,values) in fields
			@assert size(values,1) == n "$name: expected $n rows"
			array(io, name, values)
		end
		println(io, "</$tag>")
	end
	open(path, "w") do io
		println(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">")
		println(io, "<UnstructuredGrid>\n<Piece NumberOfPoints=\"$nnodes\" NumberOfCells=\"$nels\">")
		section(io, "PointData", pointdata, nnodes)
		section(io, "CellData", celldata, nels)
		section(io, "Points", ("Points"=>hcat(mesh.nodes[:,1:2], zeros(nnodes)),), nnodes)
		println(io, "<Cells>")
		array(io, "connectivity", Int64.(reduce(vcat, mesh.connectivity)) .- 1)
		array(io, "offsets", collect(Int64, nn:nn:nn*nels))
		array(io, "types", fill(UInt8(nn == 3 ? 5 : 22), nels))
		println(io, "</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>")
	end
	return path
end

# Collection of vtu files with their times. ParaView opens it as a time series.
function writePVD(path::String, times, files)
	open(path, "w") do io
		println(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\">\n<Collection>")
		foreach((t,file)->println(io, "<DataSet timestep=\"$t\" file=\"$file\"/>"), times, files)
		println(io, "</Collection>\n</VTKFile>")
	end
	return path
end
