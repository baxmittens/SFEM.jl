# Unit square: supported at the left and the bottom, heated uniformly, loaded at the right.
# Stresses and temperature are constant, thus every element type has to reproduce the exact solution.
include("common.jl")

function patchtestDirichletM(mesh)
	inds_left = nodesAt(mesh, "left")
	inds_bottom = nodesAt(mesh, "bottom")
	return (ΔU, U, nodes, dofmap, actt) -> vcat(dofmap[1,inds_left], dofmap[2,inds_bottom])
end

showPatchtest(dom) = showResults(dom, xStart=SVector{2,Float64}(0.5,0.0), xEnd=SVector{2,Float64}(0.5,1.0), nsamplepoints=40,
	valkeys_dom=[[:U, :σ, :εpl],[:ΔT, :q]])
