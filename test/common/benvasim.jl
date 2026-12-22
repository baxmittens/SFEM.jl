# Heat emitting canister in a backfilled drift
include("common.jl")

function lin_func(x,xmin,ymin,xmax,ymax)
	a = (ymax-ymin)/(xmax-xmin)
	b = ymax-a*xmax
	return a*x+b
end

## Material
# physical group 1: canister, 2: backfill, 3: host rock (materialID 0, 1, 2)
matpars = Dict(
	1=>MatPars(6700.0, 500.0, 1.7e-05, 1.7e-05, 1.7e-05, 16.0, 16.0, 0.0, 195_000_000_000.0, 0.3, Inf, 0),
	2=>MatPars(1575.0, 1090.0, 2.5e-5, 2.5e-5, 2.5e-5, 1.17, 1.17, 0.0, 100_000_000.0, 0.1, Inf, 1),
	3=>MatPars(2495.0, 1060.0, 2e-5, 2e-5, 2e-5, 1.84, 1.84, 0.0, 5_000_000_000.0, 0.3, Inf, 2)
)

## Body forces
# The heat source of the canister decreases linearly from 51 to 0 in the first 1000 years
function canisterSource(matpars, t)
	if t > 31557600000 || matpars.materialID != 0
		return 0.0
	else
		return lin_func(t,0.0,51.0,31557600000.0,0.0)
	end
end
bodyforceT(x, matpars, actt) = actt < 2 ? 0.0 : canisterSource(matpars, ts[actt]::Float64)

## Boundary conditions
function benvasimDirichletM(ΔU, U, nodes, dofmap, actt)
	bottom_bc_y = dofmap[2,nodesAt(nodes, 2, -100.0)]
	left_bc_x = dofmap[1,nodesAt(nodes, 1, -25.0)]
	right_bc_x = dofmap[1,nodesAt(nodes, 1, 25.0)]
	return vcat(bottom_bc_y, left_bc_x, right_bc_x)
end
function benvasimDirichletT(ΔU, U, nodes, dofmap, actt)
	bottom_bc = dofmap[1,nodesAt(nodes, 2, -100.0)]
	top_bc = dofmap[1,nodesAt(nodes, 2, 100.0)]
	return vcat(bottom_bc, top_bc)
end

topEnd(x) = isapprox(x[2],100.0,atol=1e-5)

showBenvasim(dom; valkeys_dom=[[:U, :σ],[:ΔT, :q]], fieldrows=true) = showResults(dom, xStart=SVector{2,Float64}(0.0,0.0), xEnd=SVector{2,Float64}(25.0,12.5), 
	nsamplepoints=2000, valkeys_line=[:U_1, :U_2, :σ_1, :σ_2, :σ_3, :ΔT_1], valkeys_dom=valkeys_dom, flipaxes=false, fieldrows=fieldrows)
