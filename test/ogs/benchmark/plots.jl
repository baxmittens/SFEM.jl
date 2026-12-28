# Figures of benchmark.jl. CairoMakie draws without a graphics card or a display.
using CairoMakie

const INK, INK2, GRID = colorant"#191919", colorant"#666666", colorant"#e6e6e6"
# Color, marker and line style of each variant
const STYLE = Dict("umfpack"=>(colorant"#2a78d6",:circle,:solid), "umfpack1"=>(colorant"#1baf7a",:rect,:dash), 
	"pardiso"=>(colorant"#4a3aa7",:diamond,:solid), "OGS"=>(colorant"#eb6834",:utriangle,:solid))
const PARTS = ((:assembly_s,"Assembly",colorant"#2a78d6"), (:solve_s,"Linear solver",colorant"#c3c2b7"), (:post_s,"State variables and results",colorant"#1baf7a"))
variant(r) = r.code == "OGS" ? "OGS" : r.solver
variants(runs) = [v for v in ("umfpack","umfpack1","pardiso","OGS") if any(r->variant(r) == v, runs)]
of(runs, problem, v) = sort(filter(r->r.problem == problem && variant(r) == v, runs), by=r->r.threads)

theme() = Theme(fontsize=14, textcolor=INK, backgroundcolor=:white, Axis=(xgridcolor=GRID, ygridcolor=GRID, topspinevisible=false, rightspinevisible=false,
	bottomspinecolor=INK2, leftspinecolor=INK2, xtickcolor=INK2, ytickcolor=INK2, xticklabelcolor=INK2, yticklabelcolor=INK2, xlabelcolor=INK2, ylabelcolor=INK2, 
	titlealign=:left, titlesize=15), Legend=(framevisible=false, orientation=:horizontal))
heading!(f, title, subtitle) = (Label(f[1,1:end], title, fontsize=22, font=:bold, halign=:left, tellwidth=false); Label(f[2,1:end], subtitle, color=INK2, halign=:left, tellwidth=false))
number(x) = x >= 100 ? @sprintf("%.0f", x) : x >= 10 ? @sprintf("%.1f", x) : @sprintf("%.2f", x)

# Time of the complete computation and its parts
function plotSpeed(runs)
	problems,vs = unique(r.problem for r in runs),variants(runs)
	nbars = maximum(length(of(runs,p,v)) for p in problems for v in vs)
	f = Figure(size=(max(800,120+370*length(vs)), 170+length(problems)*(90+30*nbars)))
	for (i,p) in enumerate(problems)
		tmax = maximum(r.total_s for r in runs if r.problem == p)
		for (j,v) in enumerate(vs)
			sel = of(runs, p, v)
			isempty(sel) && continue
			ax = Axis(f[2+i,j], title=PROBLEMS[p]*"\n"*label(sel[1]), yreversed=true, yticks=(eachindex(sel), string.(Int.(getfield.(sel,:threads)))),
				xlabel=i == length(problems) ? "s" : "", ylabel=j == 1 ? "threads" : "", ygridvisible=false, yticksvisible=false)
			offset = zeros(length(sel))
			for (part,_,color) in PARTS
				vals = getfield.(sel, part)
				barplot!(ax, eachindex(sel), vals, offset=offset, direction=:x, color=color, gap=0.3, strokecolor=:white, strokewidth=1)
				offset .+= vals
			end
			text!(ax, offset, eachindex(sel), text=number.(offset), align=(:left,:center), offset=(5,0), fontsize=13)
			limits!(ax, 0, 1.18*tmax, length(sel)+0.6, 0.4)
		end
	end
	Legend(f[3+length(problems),1:end], [PolyElement(color=c) for (_,_,c) in PARTS], [l for (_,l,_) in PARTS])
	heading!(f, "Computing time", "Sum of all time steps. The start of the program, the compilation and the search for the equilibrium are not included.")
	return f
end

# Time against the number of threads for each part
function plotScaling(runs)
	problems,vs = unique(r.problem for r in runs),variants(runs)
	columns = (("One assembly [ms]",r->r.assembly_ms), ("One solution [ms]",r->r.solve_ms), ("State variables and results, per step [ms]",r->1e3*r.post_s/r.steps), ("Complete computation [s]",r->r.total_s))
	threads = sort(unique(Int(r.threads) for r in runs))
	f = Figure(size=(1500, 170+340*length(problems)))
	for (i,p) in enumerate(problems), (j,(title,val)) in enumerate(columns)
		ax = Axis(f[2+i,j], title=PROBLEMS[p]*"\n"*title, xscale=log2, yscale=log10, xticks=(threads, string.(threads)), xlabel=i == length(problems) ? "threads" : "",
)
		all = Float64[]
		for v in vs
			sel = filter(r->val(r) > 0, of(runs, p, v))
			isempty(sel) && continue
			x,y = getfield.(sel,:threads),val.(sel)
			append!(all, y)
			if v == first(vs)
				lines!(ax, x, y[1]*x[1]./x, color=INK2, linestyle=:dot, linewidth=1.5)
			end
			color,marker,linestyle = STYLE[v]
			scatterlines!(ax, x, y, color=color, marker=marker, linestyle=linestyle, linewidth=2, markersize=11, strokecolor=:white, strokewidth=1)
		end
		isempty(all) && continue
		xlims!(ax, first(threads)/1.2, last(threads)*1.2)
		lo,hi = minimum(all)/1.8,maximum(all)*1.8
		ticks = filter(t->lo <= t <= hi, [d*10.0^k for k in -4:6 for d in (1,2,5)])
		length(ticks) > 9 && (ticks = filter(t->isinteger(round(log10(t), digits=6)), ticks))
		ax.yticks = (ticks, [@sprintf("%g",t) for t in ticks])
		ylims!(ax, lo, hi)
	end
	entries = Any[[LineElement(color=STYLE[v][1],linestyle=STYLE[v][3],linewidth=2), MarkerElement(color=STYLE[v][1],marker=STYLE[v][2],markersize=11)] for v in vs]
	names = [label(first(filter(r->variant(r) == v, runs))) for v in vs]
	Legend(f[3+length(problems),1:end], vcat(entries, [LineElement(color=INK2,linestyle=:dot,linewidth=1.5)]), vcat(names, "ideal scaling"))
	heading!(f, "Scaling with the number of threads", "Medians of all assemblies and solutions. Both axes are logarithmic, lower is faster.")
	return f
end

# Newton convergence of up to 10 time steps. The beam shows the increments if OGS was used too, since OGS has no residual.
function plotConvergence(history, problem)
	sel = filter(h->h.problem == problem, history)
	codes = unique(h.code for h in sel)
	quantity = "OGS" in codes && problem == "beam" ? :dx : :residual
	quantity == :residual && (codes = ["SFEM"])
	steps = sort(unique(Int(h.step) for h in sel if h.code in codes))
	isempty(steps) && return nothing # e.g. all runs of SFEM failed
	# Steps with a single iteration show nothing
	nits(step) = count(h->h.step == step && h.code == "SFEM", sel)
	several = filter(step->nits(step) > 1, steps)
	note = isempty(several) || quantity == :dx || length(several) == length(steps) ? "" : " $(length(steps)-length(several)) of $(length(steps)) steps needed one iteration only and are not shown."
	!isempty(several) && quantity == :residual && (steps = several)
	length(steps) > 10 && (steps = steps[unique(round.(Int, range(1, length(steps), 10)))])
	ncol = min(5, length(steps))
	niter = maximum(Int(h.iteration) for h in sel if h.step in steps && h.code in codes)
	valid = filter(x->isfinite(x) && x > 0, [getfield(h,quantity) for h in sel if h.code in codes])
	push!(valid, quantity == :dx ? 1e-8 : 1e-10)
	lo,hi = floor(Int,log10(minimum(valid)))-1,ceil(Int,log10(maximum(valid)))+1
	exponents = LogTicks(collect(lo:max(1,(hi-lo)÷4):hi))
	f = Figure(size=(max(1000,260*ncol), 170+290*cld(length(steps),ncol)))
	for (k,step) in enumerate(steps)
		i,j = fldmod1(k, ncol)
		ax = Axis(f[2+i,j], title="Step $step", yscale=log10, xticks=1:niter, yticks=exponents, xlabel="iteration", xgridvisible=false, yticklabelsvisible=j == 1,
			ylabel=j == 1 ? (quantity == :dx ? "‖Δu‖" : "relative residual") : "")
		hlines!(ax, quantity == :dx ? 1e-8 : 1e-10, color=INK2, linestyle=:dash, linewidth=1)
		for code in sort(codes) # OGS first with larger markers, since both are often identical
			hs = filter(h->h.step == step && h.code == code, sel)
			y = [getfield(h,quantity) for h in hs]
			color,marker,_ = STYLE[code == "OGS" ? "OGS" : "umfpack"]
			ok = findall(x->isfinite(x) && x > 0, y)
			isempty(ok) || scatterlines!(ax, ok, y[ok], color=color, marker=marker, linewidth=code == "OGS" ? 5 : 2, markersize=code == "OGS" ? 17 : 9, strokecolor=:white, strokewidth=1)
			# solved without a residual: the increment was negligible
			quantity == :residual && length(ok) < length(y) && text!(ax, 0.97, 0.95, text="stopped by the increment\nin iteration $(length(y))", space=:relative, align=(:right,:top), fontsize=12, color=INK2)
		end
		xlims!(ax, 0.5, niter+0.5)
		ylims!(ax, 10.0^lo, 10.0^hi)
	end
	if length(codes) > 1
		Legend(f[3+cld(length(steps),ncol),1:end], [[LineElement(color=STYLE[v][1],linewidth=2), MarkerElement(color=STYLE[v][1],marker=STYLE[v][2],markersize=11)] for v in ("umfpack","OGS")], ["SFEM","OGS"])
	end
	heading!(f, "Newton convergence: "*PROBLEMS[problem], quantity == :dx ? "Norm of the displacement increment. Dashed: limit of SFEM, which also stops at a relative residual of 1e-10." :
		"Largest residual of the processes relative to their forces, after each iteration. Dashed: limit."*note)
	return f
end

function plotAll(dir, runs, history)
	with_theme(theme()) do
		write(name, f) = isnothing(f) || save(joinpath(dir, "$name.png"), f, px_per_unit=2)
		write("speed", plotSpeed(runs))
		write("scaling", plotScaling(runs))
		foreach(p->write("convergence_$p", plotConvergence(history, p)), unique(h.problem for h in history))
	end
end
