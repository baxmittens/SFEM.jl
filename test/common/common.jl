# Loaded by all examples
import LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(Base.Threads.nthreads())

using StaticArrays
import SFEM: LinearElasticity, HeatConduction, HydraulicFlow
import SFEM.Elements: MatPars, porousMedium, bodyforceM, bodyforceT, bodyforceH, gravityH
import SFEM.MeshReader: GmshMesh, cornerMesh
import SFEM.Domains: Domain, tsolve!, equilibrium!
import SFEM.Setup: createStates, createProcess, ndofs, nodesAt

modelpath(name) = joinpath(@__DIR__, "..", "..", "models", "2d", name)

# Body forces are global functions and survive from one example to the next in the same Julia session.
# They are reset here, examples with body forces define them afterwards.
bodyforceM(x, matpars, actt) = SVector{2,Float64}(0.0,0.0)
bodyforceT(x, matpars, actt) = 0.0
bodyforceH(x, matpars, actt) = 0.0
gravityH(x, matpars, actt) = SVector{2,Float64}(0.0,0.0)

# Dirichlet conditions are functions fun(ΔU, U, nodes, dofmap, actt)->Vector{Int}, which set the increments ΔU 
# of the prescribed dofs and return their indices. nodesAt(mesh, "left") selects the nodes of a named boundary.
noDirichlet(ΔU, U, nodes, dofmap, actt) = Int[]

# Show the results. GLMakie is only loaded if something is plotted.
function showResults(dom; kwargs...)
	if !isdefined(Main, :plotResults)
		Base.include(Main, joinpath(@__DIR__, "..", "..", "src", "Plotting.jl"))
	end
	f = Base.invokelatest(getglobal(Main, :plotResults), dom; kwargs...)
	Base.invokelatest(display, f)
	return f
end
