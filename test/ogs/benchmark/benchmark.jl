# Speed, scaling with the number of threads and convergence of the plastic beam (example2.jl) and of the repository
# (example1.jl, thermo-richards-mechanics). Needs neither a graphics card nor VTUFileHandler.
#
#   julia --project=. -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=. benchmark.jl --quick                  # short test of everything
#   julia --project=. benchmark.jl                          # complete benchmark
#   julia --project=. benchmark.jl --plot=results/...       # plot the results of a run again, also reads logs of OGS
#                                                           # that are missing in the tables
#
# Options (name=value):
#   --threads=1,2,4,8     default: 1, 2, 4, ... up to the number of cores
#   --problems=beam,trm
#   --solvers=umfpack,umfpack1,pardiso
#                         umfpack : UMFPACK, BLAS uses as many threads as the assembly (as in the examples)
#                         umfpack1: UMFPACK, BLAS uses one thread
#                         pardiso : PARDISO of the MKL, as many threads as the assembly
#   --steps=30            time steps of the repository after the equilibrium (at most 116). The beam has 10, with --quick 4.
#   --ogs=/path/to/ogs    also run OGS with the same meshes, steps and numbers of threads
#   --ogs-solver=PardisoLU   or SparseLU, if OGS was built without MKL
#   --out=DIR
#
# Each measurement runs in its own process. A measurement that fails is reported and left out, the others continue.
# Files in the output directory: speed.png, scaling.png, convergence_beam.png, convergence_trm.png, runs.csv, history.csv,
# summary.md, system.txt and the complete output of all runs in logs.
using Dates, Printf, Statistics

const HERE = @__DIR__
const PROBLEMS = Dict("beam"=>"Plastic beam", "trm"=>"Repository (TRM)")

### Options

function options(args)
	opts = Dict{String,String}()
	known = ("quick","threads","problems","solvers","steps","ogs","ogs-solver","out","plot")
	for arg in args
		m = match(r"^--([a-z-]+)(?:=(.+))?$", arg)
		(isnothing(m) || !(m[1] in known) || (isnothing(m[2]) && m[1] != "quick")) && error("unknown option $arg, see the beginning of benchmark.jl")
		opts[m[1]] = something(m[2], "")
	end
	return opts
end

# Cores without hyperthreads
function ncores()
	try
		return length(unique(filter(!startswith("#"), readlines(`lscpu -p=CORE,SOCKET`))))
	catch
		return Sys.CPU_THREADS
	end
end
function defaultThreads()
	n = ncores()
	return sort(unique(vcat([2^i for i in 0:floor(Int,log2(n))], n)))
end

### Measurements. All numbers are taken from the output of the codes.

# Parts of one time step: times of all assemblies and solutions [s], time of the postprocessing [s], Newton history
newStep() = (assembly=Float64[], solve=Float64[], post=Float64[], dx=Float64[], res=Float64[])

function parseSFEM(log, problem)
	lines = split(log, '\n')
	start = findlast(==("MEASURE"), lines)
	(isnothing(start) || !any(startswith("END "), lines[start:end])) && return nothing
	steps = [newStep()]
	tint = 0.0
	for line in lines[start:end]
		step = steps[end]
		if (m = match(r"^Integrating element matrices took (\S+) seconds", line)) !== nothing
			tint = parse(Float64, m[1])
		elseif (m = match(r"^Assembling blfs and lfs took (\S+) seconds", line)) !== nothing
			push!(step.assembly, tint+parse(Float64, m[1]))
		elseif (m = match(r"^Solving the linear system took (\S+) seconds", line)) !== nothing
			push!(step.solve, parse(Float64, m[1]))
		elseif (m = match(r"^step \d+: normdU = ([^\s,]+)(?:, residual = (\S+))?", line)) !== nothing
			push!(step.dx, parse(Float64, m[1]))
			push!(step.res, isnothing(m[2]) ? NaN : parse(Float64, m[2]))
		elseif (m = match(r"^\s*([\d.]+) seconds\b", line)) !== nothing
			push!(step.post, parse(Float64, m[1]))
			length(step.post) == 2 && push!(steps, newStep()) # state variables and results, end of the step
		end
	end
	pop!(steps)
	problem == "beam" && popfirst!(steps) # first step without any load
	return steps
end

function parseOGS(log, problem)
	# The last line of a successful run depends on the version of OGS
	occursin(r"OGS (terminated|completed) on", log) && !occursin(r"^(error|critical):"m, log) || return nothing
	numbers = [parse(Int, m[1]) for m in eachmatch(r"Time step #(\d+) started", log)]
	parts = split(log, r"Time step #\d+ started")[2:end]
	first = problem == "trm" ? 21 : 1 # some versions also have a step 0. trm: the first 20 steps find the equilibrium
	return map(parts[numbers .>= first]) do part
		vals(r) = [parse(Float64, m[1]) for m in eachmatch(r, part)]
		assembly, solve = vals(r"Assembly took (\S+) s"), vals(r"Linear solver took (\S+) s")
		total = vals(r"Time step #\d+ took (\S+) s")
		dx = problem == "beam" ? vals(r"\|dx\|=([^\s,]+)") : fill(NaN, length(solve))
		(assembly=assembly, solve=solve, post=[max(0.0, sum(total)-sum(assembly)-sum(solve))], dx=dx, res=fill(NaN,length(dx)))
	end
end

function execute(cmd, logfile)
	open(logfile, "w") do io
		return success(pipeline(ignorestatus(cmd), stdout=io, stderr=io))
	end
end

function runSFEM(problem, solver, n, steps, dir)
	name = "$(problem)_SFEM_$(solver)_$n"
	kind, solverthreads = solver == "umfpack1" ? ("umfpack", 1) : (solver, n)
	result = joinpath(dir, "$name.bin")
	cmd = `$(Base.julia_cmd()[1]) --startup-file=no --project=$HERE --threads=$n $(joinpath(HERE,"worker.jl")) $problem $kind $solverthreads $steps $result`
	logfile = joinpath(dir, "logs", "$name.log")
	ok = execute(addenv(cmd, "MKL_NUM_THREADS"=>solverthreads, "OMP_NUM_THREADS"=>solverthreads), logfile)
	parsed = ok ? parseSFEM(read(logfile, String), problem) : nothing
	U = isfile(result) ? collect(reinterpret(Float64, read(result))) : Float64[]
	rm(result, force=true)
	return parsed, U, logfile
end

# Copy of the OGS project with the chosen solver and the same time steps
function prepareOGS(problem, solver, steps, dir)
	src = joinpath(HERE, "..", problem == "beam" ? "Example2" : "Example1", "run")
	prj = joinpath(dir, "ogs_$problem")
	mkpath(prj)
	for file in readdir(src)
		endswith(file, r"\.(prj|xml|gml|vtu)") && cp(joinpath(src,file), joinpath(prj,file), force=true)
	end
	changefile(file, change) = (path = joinpath(prj,file); str = read(path, String); new = replace(str, change); write(path, new); new)
	problem == "beam" && changefile("Balken.prj", r"<t_end>.*?</t_end>"=>"<t_end>$(steps/10)</t_end>")
	str = changefile(problem == "beam" ? "Balken.prj" : "07_linear_solver_T.xml", r"<solver_type>(SparseLU|PardisoLU)</solver_type>"=>"<solver_type>$solver</solver_type>")
	@assert occursin(">$solver<", str) "solver not found in the OGS project"
	if problem == "trm"
		ts = parse.(Float64, readlines(joinpath(src, "..", "timesteps.txt")))
		changefile("05_time_loop_THM.xml", r"<t_end>.*?</t_end>"=>"<t_end>$(ts[steps+1])</t_end>")
	end
	return prj, problem == "beam" ? "Balken.prj" : "00_test_THM.prj"
end

function runOGS(ogs, problem, solver, n, steps, dir)
	prj,file = prepareOGS(problem, solver, steps, dir)
	out = mktempdir()
	logfile = joinpath(dir, "logs", "$(problem)_OGS_$n.log")
	cmd = addenv(Cmd(`$ogs -o $out $file`, dir=prj), "OGS_ASM_THREADS"=>n, "OMP_NUM_THREADS"=>n, "MKL_NUM_THREADS"=>n)
	execute(cmd, logfile)
	rm(out, recursive=true, force=true)
	return parseOGS(read(logfile, String), problem), logfile
end

### Tables. Everything that is plotted is read from these files.

const COLUMNS = ("problem","code","solver","threads","steps","assemblies","assembly_ms","solves","solve_ms","assembly_s","solve_s","post_s","total_s","difference")

function row(problem, code, solver, n, steps, difference)
	all(f) = reduce(vcat, getfield.(steps, f))
	a,s,p = all(:assembly),all(:solve),all(:post)
	return (problem,code,solver,n,length(steps),length(a),1e3*median(a),length(s),1e3*median(s),sum(a),sum(s),sum(p),sum(a)+sum(s)+sum(p),difference)
end

function writeCSV(path, columns, rows)
	open(path, "w") do io
		println(io, join(columns, ","))
		foreach(r->println(io, join(r, ",")), rows)
	end
end
function readCSV(path)
	lines = readlines(path)
	columns = Tuple(Symbol.(split(lines[1], ",")))
	value(str) = something(tryparse(Float64, str), String(str))
	return [NamedTuple{columns}(Tuple(value.(split(l, ",")))) for l in lines[2:end]]
end

label(r) = r.code == "OGS" ? "OGS, $(r.solver)" : Dict("umfpack"=>"SFEM, UMFPACK (BLAS: all threads)", "umfpack1"=>"SFEM, UMFPACK (BLAS: 1 thread)", "pardiso"=>"SFEM, PARDISO")[r.solver]

function writeSummary(path, runs, failed)
	open(path, "w") do io
		println(io, "# Benchmark ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
		for problem in unique(r.problem for r in runs)
			sel = filter(r->r.problem == problem, runs)
			println(io, "\n## ", PROBLEMS[problem], ", ", Int(sel[1].steps), " steps\n")
			println(io, "| | threads | assembly [ms] | solution [ms] | assembly total [s] | solution total [s] | postprocessing [s] | total [s] | systems solved | difference |")
			println(io, "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
			for r in sel
				println(io, @sprintf("| %s | %d | %.1f | %.1f | %.2f | %.2f | %.2f | %.2f | %d | %.1e |", label(r), r.threads, r.assembly_ms, r.solve_ms, r.assembly_s, r.solve_s, r.post_s, r.total_s, r.solves, r.difference))
			end
		end
		println(io, "\nAssembly and solution in ms are medians. difference: largest difference of the final displacements to the first run of SFEM, relative to the largest displacement.")
		isempty(failed) || println(io, "\n## Failed\n\n", join("- " .* failed, "\n"))
	end
end

function writeSystem(path)
	open(path, "w") do io
		println(io, "Julia ", VERSION, ", ", ncores(), " cores, ", Sys.CPU_THREADS, " hardware threads, ", Sys.total_memory()÷2^30, " GB\n", Sys.cpu_info()[1].model, "\n")
		try
			println(io, read(`lscpu`, String))
		catch
		end
	end
end

function benchmark(opts)
	quick = haskey(opts, "quick")
	list(name, default) = haskey(opts, name) ? String.(split(opts[name], ",")) : default
	threads = parse.(Int, list("threads", string.(quick ? unique([1, min(4, ncores())]) : defaultThreads())))
	problems, solvers = list("problems", ["beam","trm"]), list("solvers", ["umfpack","umfpack1","pardiso"])
	@assert all(in(keys(PROBLEMS)), problems) && all(in(("umfpack","umfpack1","pardiso")), solvers) "unknown problem or solver"
	if "pardiso" in solvers && Sys.ARCH !== :x86_64
		println("PARDISO is left out, the MKL only exists for x86.")
		filter!(!=("pardiso"), solvers)
	end
	steps = parse(Int, get(opts, "steps", quick ? "3" : "30"))
	@assert 2 <= steps <= 116
	dir = abspath(get(opts, "out", joinpath(HERE, "results", Dates.format(now(), "yyyy-mm-dd_HHMM"))))
	mkpath(joinpath(dir, "logs"))
	writeSystem(joinpath(dir, "system.txt"))
	println("Threads: ", join(threads, ", "), "\nResults: ", dir)

	runs, history, failed = [], [], String[]
	# Tables are written after each run, thus nothing is lost if the benchmark is interrupted
	function add!(problem, code, solver, n, steps, difference)
		push!(runs, row(problem, code, solver, n, steps, difference))
		if !any(h->h[1] == problem && h[2] == code, history)
			for (k,s) in enumerate(steps), i in eachindex(s.dx)
				push!(history, (problem, code, k, i, s.dx[i], s.res[i]))
			end
		end
		writeCSV(joinpath(dir, "runs.csv"), COLUMNS, runs)
		writeCSV(joinpath(dir, "history.csv"), ("problem","code","step","iteration","dx","residual"), history)
	end
	function report(name, t, result, logfile)
		println(@sprintf("%-32s %7.1f s  %s", name, t, isnothing(result) ? "FAILED, see $logfile" : ""))
		isnothing(result) && push!(failed, "$name: $(relpath(logfile, dir))")
	end
	for problem in problems
		nsteps = problem == "trm" ? steps : quick ? 4 : 10
		Uref = Float64[]
		for solver in solvers, n in threads
			solver == "umfpack1" && n == 1 && "umfpack" in solvers && continue # the same as umfpack
			t = @elapsed (result,U,logfile) = runSFEM(problem, solver, n, nsteps, dir)
			report("$problem SFEM $solver $n", t, result, logfile)
			isnothing(result) && continue
			isempty(Uref) && (Uref = U)
			add!(problem, "SFEM", solver, n, result, maximum(abs, U-Uref)/maximum(abs, Uref))
		end
		haskey(opts, "ogs") || continue
		solver = get(opts, "ogs-solver", "PardisoLU")
		for n in threads
			t = @elapsed (result,logfile) = runOGS(opts["ogs"], problem, solver, n, nsteps, dir)
			report("$problem OGS $solver $n", t, result, logfile)
			isnothing(result) || add!(problem, "OGS", solver, n, result, NaN)
		end
	end
	isempty(runs) && error("all runs failed, see $(joinpath(dir, "logs"))")
	writeSummary(joinpath(dir, "summary.md"), readCSV(joinpath(dir, "runs.csv")), failed)
	return dir
end

# Adds the runs of OGS whose logs exist, but which are missing in the tables
function addMissingOGS(dir)
	runs, history = Any[readCSV(joinpath(dir, "runs.csv"))...], Any[readCSV(joinpath(dir, "history.csv"))...]
	logs = [(m[1], parse(Int, m[2]), m.match) for m in match.(r"^(beam|trm)_OGS_(\d+)\.log$", readdir(joinpath(dir, "logs"))) if !isnothing(m)]
	added = String[]
	for (problem,n,file) in sort(logs)
		any(r->r.problem == problem && r.code == "OGS" && r.threads == n, runs) && continue
		log = read(joinpath(dir, "logs", file), String)
		steps = parseOGS(log, problem)
		(isnothing(steps) || isempty(steps)) && (println("$file: no successful run"); continue)
		m = match(r"direct linear solver (\w+)", log)
		push!(runs, NamedTuple{Symbol.(COLUMNS)}(row(problem, "OGS", isnothing(m) ? "unknown" : m[1], n, steps, NaN)))
		if !any(h->h.problem == problem && h.code == "OGS", history)
			for (k,s) in enumerate(steps), i in eachindex(s.dx)
				push!(history, (problem=problem, code="OGS", step=k, iteration=i, dx=s.dx[i], residual=s.res[i]))
			end
		end
		push!(added, file)
	end
	isempty(added) && return
	println("Added from the logs: ", join(added, ", "))
	writeCSV(joinpath(dir, "runs.csv"), COLUMNS, runs)
	writeCSV(joinpath(dir, "history.csv"), ("problem","code","step","iteration","dx","residual"), history)
	summary = joinpath(dir, "summary.md")
	failed = isfile(summary) ? [l[3:end] for l in readlines(summary) if startswith(l, "- ") && !any(f->endswith(l, f), added)] : String[]
	writeSummary(summary, readCSV(joinpath(dir, "runs.csv")), failed)
end

opts = options(ARGS)
dir = haskey(opts, "plot") ? abspath(opts["plot"]) : benchmark(opts)
haskey(opts, "plot") && addMissingOGS(dir)
include("plots.jl")
plotAll(dir, readCSV(joinpath(dir, "runs.csv")), readCSV(joinpath(dir, "history.csv")))
println("Figures and tables: ", dir)
