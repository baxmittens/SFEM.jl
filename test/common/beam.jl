# Cantilever 10 x 1: left end clamped, displacement controlled right end
include("common.jl")

# The vertical displacement of the right end grows linearly in time from 0 to uend. fixed_x defines whether 
# the right end is also fixed horizontally.
function beamDirichletM(ts, uend; fixed_x)
	Uvals = range(0,uend,length(ts))
	return function (ΔU, U, nodes, dofmap, actt)
		inds_left = nodesAt(nodes, 1, 0.0)
		inds_right = nodesAt(nodes, 1, 10.0)
		left_bc_x = dofmap[1,inds_left]
		left_bc_y = dofmap[2,inds_left]
		right_bc_x = dofmap[1,inds_right]
		right_bc_y = dofmap[2,inds_right]
		ΔU[right_bc_y] .= Uvals[actt] .- U[right_bc_y]
		return fixed_x ? vcat(left_bc_x, left_bc_y, right_bc_x, right_bc_y) : vcat(left_bc_x, left_bc_y, right_bc_y)
	end
end

rightEnd(x) = isapprox(x[1],10.0,atol=1e-5)

# Steel with yield stress 200 MPa
matpars = MatPars(7000.0, 450.0, 1e-5, 1e-5, 1e-5, 50.0, 50.0, 0.0, 2.1e11, 0.3, 2e8, 0)

showBeam(dom) = showResults(dom, xStart=SVector{2,Float64}(0.5,0.0), xEnd=SVector{2,Float64}(0.5,1.0))
