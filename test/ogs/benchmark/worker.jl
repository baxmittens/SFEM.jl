# One measurement in its own process, started by benchmark.jl:
#   julia -t THREADS worker.jl beam|trm umfpack|pardiso SOLVERTHREADS STEPS RESULTFILE
# Runs the example as it is, except for the meshes (binary files), the plot and the solution, which is done here:
# first two steps for the compilation, then the measurement. The output of SFEM contains all times, benchmark.jl reads it.
import LinearAlgebra
import SFEM.Domains: tsolve!, equilibrium!
include("meshes.jl")

problem, solver, resultfile = ARGS[1], ARGS[2], ARGS[5]
const solverthreads, nsteps = parse(Int, ARGS[3]), parse(Int, ARGS[4])
meshfile = joinpath(@__DIR__, "meshes", "$problem.bin")
example = joinpath(@__DIR__, "..", problem == "beam" ? "example2.jl" : "example1.jl")

# Replacements in the example
function change(ex)
	ex isa Expr || return ex
	str = string(ex)
	ex.head === :call && ex.args[1] === :include && occursin("vtu.jl", str) && return nothing
	ex.head === :macrocall && occursin(r"tsolve!|equilibrium!", str) && return nothing
	if ex.head === :(=)
		ex.args[1] === :plotting && return :(plotting = false)
		ex.args[1] in (:mesh, :meshM) && return :($(ex.args[1]) = $readMesh($meshfile))
	end
	return ex
end
const M = Module(:Example)
Core.eval(M, :(include(path) = Base.include($M, path)))
Base.include(change, M, example)
LinearAlgebra.BLAS.set_num_threads(solver == "umfpack" ? solverthreads : 1) # common.jl uses the number of Julia threads
solver == "pardiso" && include("pardiso.jl")

function solve(dom, ts, problem)
	dom.timesteps = ts
	problem == "trm" && equilibrium!(dom, nsteps=1)
	println("MEASURE")
	t = @elapsed tsolve!(dom)
	println("END ", t)
end
dom = @invokelatest getglobal(M, :dom)
ts = copy(dom.timesteps)
last = min(nsteps+1, length(ts))
@invokelatest solve(dom, ts[1:3], problem)
GC.gc()
println("RUN threads=$(Threads.nthreads()) solver=$solver solverthreads=$solverthreads elements=$(dom.nels) unknowns=$(dom.ndofs)")
@invokelatest solve(dom, ts[1:last], problem)
write(resultfile, dom.mma.U[vec(dom.processes[1].dofmap)]) # displacements
