# Water saturated clay column 1 x 1 under gravity: fixed vertically at the bottom and horizontally at the sides,
# drained at the top. All other boundaries are impermeable.
include("common.jl")

## Material
E_c, ν_c = 1e7, 0.3
E_oed = E_c*(1-ν_c)/((1+ν_c)*(1-2ν_c))
k_H = 1e-14 # permeability / viscosity
matpars = MatPars(2000.0, 1000.0, 1e-5, 1e-5, 1e-5, 1.5, 1.5, 0.0, E_c, ν_c, Inf, 0, k_Hx=k_H, S=1e-9, α_B=1.0, β=1e-4, ϱ_w=1000.0)

## Gravity, acts on the saturated medium (density ϱ) and on the pore water (density ϱ_w)
bodyforceM(x, matpars, actt) = SVector{2,Float64}(0.0,-9.81)
gravityH(x, matpars, actt) = SVector{2,Float64}(0.0,-9.81)
hydrostatic(x) = 1000.0*9.81*(1.0-x[2])

## Boundary conditions
function columnDirichletM(mesh)
	inds_sides = nodesAt(mesh, ["left", "right"])
	inds_bottom = nodesAt(mesh, "bottom")
	return (ΔU, U, nodes, dofmap, actt) -> vcat(dofmap[1,inds_sides], dofmap[2,inds_bottom])
end
# p = 0 at the top
function drainedTop(mesh)
	inds = nodesAt(mesh, "top")
	return function (ΔU, U, nodes, dofmap, actt)
		dofs = dofmap[1,inds]
		ΔU[dofs] .= -U[dofs]
		return dofs
	end
end

showColumn(dom; kwargs...) = showResults(dom, xStart=SVector{2,Float64}(0.5,0.0), xEnd=SVector{2,Float64}(0.5,1.0), nsamplepoints=100; kwargs...)
