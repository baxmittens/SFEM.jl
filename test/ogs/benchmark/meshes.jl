# The meshes of example1.jl and example2.jl in a simple binary format, so that the benchmark does not need VTUFileHandler.
# Create them again after a change of the meshes, in an environment with VTUFileHandler: julia meshes.jl
import SFEM.MeshReader: GmshMesh

function writeMesh(path, mesh::GmshMesh)
	open(path, "w") do io
		ints(v) = write(io, htol.(Int32.(v)))
		names = sort(collect(keys(mesh.boundaries)))
		ints([size(mesh.nodes,1), length(mesh.connectivity), length(mesh.connectivity[1]), length(names)])
		write(io, htol.(mesh.nodes[:,1:2]))
		ints(reduce(vcat, mesh.connectivity))
		ints(mesh.elemPhysNums)
		for name in names
			lines = mesh.boundaries[name]
			ints([ncodeunits(name), length(lines), length(lines[1])])
			write(io, name)
			ints(reduce(vcat, lines))
		end
	end
end

function readMesh(path)
	open(path) do io
		ints(n) = Int.(ltoh.(read!(io, Vector{Int32}(undef, n))))
		groups(v, n) = [v[i:i+n-1] for i in 1:n:length(v)]
		nnodes,nels,n,nboundaries = ints(4)
		nodes = hcat(ltoh.(read!(io, Matrix{Float64}(undef, nnodes, 2))), zeros(nnodes))
		connectivity = groups(ints(n*nels), n)
		matids = ints(nels)
		boundaries = Dict{String,Vector{Vector{Int}}}()
		for _ in 1:nboundaries
			len,nlines,nl = ints(3)
			name = String(read(io, len))
			boundaries[name] = groups(ints(nlines*nl), nl)
		end
		return GmshMesh(nodes, connectivity, matids, boundaries=boundaries)
	end
end

if abspath(PROGRAM_FILE) == @__FILE__
	include("../../common/vtu.jl")
	run1, run2 = joinpath(@__DIR__, "..", "Example1", "run"), joinpath(@__DIR__, "..", "Example2", "run")
	trm = vtuMesh(joinpath(run1, "Ansicht_II_T1_grob_quadratic.vtu"), boundaries=Dict(n=>joinpath(run1, "ansicht_ii_T1_geometry_$n.vtu") for n in ("bottom","left","right","top")))
	beam = vtuMesh(joinpath(run2, "beam.vtu"), boundaries=Dict("left"=>(x->abs(x[1]) < 1e-9), "right"=>(x->abs(x[1]-10.0) < 1e-9)))
	mkpath(joinpath(@__DIR__, "meshes"))
	for (name,mesh) in (("trm",trm), ("beam",beam))
		path = joinpath(@__DIR__, "meshes", "$name.bin")
		writeMesh(path, mesh)
		m = readMesh(path)
		same = m.nodes[:,1:2] == mesh.nodes[:,1:2] && m.connectivity == mesh.connectivity && m.elemPhysNums == mesh.elemPhysNums && m.boundaries == mesh.boundaries
		println("$name: $(length(m.connectivity)) elements, ", same ? "identical" : "ERROR: differs from the vtu file")
	end
end
