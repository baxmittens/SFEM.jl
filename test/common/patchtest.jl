# Unit square: supported at the left and the bottom, heated uniformly, loaded at the right.
# Stresses and temperature are constant, thus every element type has to reproduce the exact solution.
include("common.jl")

function patchtestDirichletM(ΔU, U, nodes, dofmap, actt)
	left_bc_x = dofmap[1,nodesAt(nodes, 1, 0.0)]
	bottom_bc_y = dofmap[2,nodesAt(nodes, 2, 0.0)]
	return vcat(left_bc_x, bottom_bc_y)
end

rightEnd(x) = isapprox(x[1],1.0,atol=1e-5)

showPatchtest(dom) = showResults(dom, xStart=SVector{2,Float64}(0.5,0.0), xEnd=SVector{2,Float64}(0.5,1.0), nsamplepoints=40,
	valkeys_dom=[[:U, :σ, :εpl],[:ΔT, :q]])
