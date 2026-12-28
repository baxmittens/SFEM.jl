# Heat generating repository in a geological cross section (7600 m x 3500 m), thermo-richards-mechanics.
# Same model as the OGS project in Example1/run (THERMO_RICHARDS_MECHANICS): meshes, materials, conditions and time steps.
#   - Tri6 for the displacements, Tri3 for temperature and pressure
#   - equilibrium! finds the steady state before heating, which starts at t = 0 (OGS uses 20 steps with 1e18 s in total)
#   - the displacements are relative to this equilibrium
#   - T is the absolute temperature [K] here
# Example1 stays saturated. With desaturation = true, the curve drift_desat prescribes the pressure in the whole
# region of material 12 (about 3000 m wide, a test of the code and not a realistic drift) during the first 10 years, down to -32 MPa (OGS project: desat.prj).
# Not contained: diffusion of vapour. In OGS it acts for S < 1 only, i.e. not without desaturation.
include("../common/common.jl")
include("../common/vtu.jl")

plotting = true
desaturation = false
rundir = joinpath(@__DIR__, "Example1", "run")

### Meshes
edge(name) = joinpath(rundir, "ansicht_ii_T1_geometry_$name.vtu")
meshM = vtuMesh(joinpath(rundir, "Ansicht_II_T1_grob_quadratic.vtu"), boundaries=Dict(n=>edge(n) for n in ("bottom","left","right","top")))
meshTH = cornerMesh(meshM)

### Materials. Van Genuchten for the clay around the repository (10-14), where suction does not act on the mechanics
water = (ϱ_w=1095.0, c_w=4200.0, λ_w=0.6, μ=0.0012, β_wT=5e-4, β_wp=3.2e-10, T_w0=298.15, p_w0=7.5e6)
rock(id, k, φ, α_B, ϱ_s, λ_s, α_T, E, ν; kwargs...) = id=>porousMedium(; k, φ, α_B, ϱ_s, c_s=576.5, λ_s, α_T, E, ν, materialID=id, water..., kwargs...)
clay(id) = rock(id, 1.19e-19, 0.245, 0.6, 2685.0, 2.45, 7e-6, 6e9, 0.3, vG_m=0.4, vG_p=42e6, χ_S=Inf)
matpars = Dict{Int,MatPars}(
	rock(0, 1.19e-14, 0.4,   0.6, 2620.0, 3.43, 1e-5, 1e8,    0.33),
	rock(1, 1.19e-18, 0.32,  0.6, 2620.0, 2.66, 7e-6, 6e9,    0.3),
	rock(2, 1.19e-14, 0.1,   0.6, 2640.0, 2.82, 1e-5, 1.5e10, 0.27),
	rock(3, 1.19e-18, 0.3,   0.6, 2650.0, 2.60, 7e-6, 6e9,    0.3),
	rock(4, 1.19e-16, 0.21,  0.6, 2700.0, 2.37, 7e-6, 6e9,    0.3),
	rock(5, 1.19e-14, 0.13,  0.6, 2700.0, 2.21, 7e-6, 6e9,    0.3),
	rock(6, 1.19e-15, 0.15,  0.5, 2730.0, 2.84, 1e-5, 1.2e10, 0.27),
	rock(7, 4.78e-15, 0.148, 0.6, 2726.0, 2.83, 7e-6, 1.21e10,0.27),
	rock(8, 8.02e-15, 0.071, 0.5, 2699.0, 2.65, 1e-5, 1.21e10,0.27),
	rock(9, 1.19e-15, 0.15,  0.5, 2700.0, 2.95, 1e-5, 1.5e10, 0.27),
	(clay(id) for id in 10:14)...)

### Time steps of OGS from t = 0 on
ts = parse.(Float64, readlines(joinpath(@__DIR__, "Example1", "timesteps.txt")))
if desaturation
	Δts = vcat(fill(86400.0,5), fill(432000.0,19), fill(15346795.0,20), 100.0, fill(63072000.0,10))
	ts = vcat(0.0, cumsum(Δts))
end
nts = length(ts)

### Loads: gravity and the heat of the waste in material 14 (piecewise linear in time)
function readCurve(name)
	str = read(joinpath(rundir, "08_curves.xml"), String)
	str = str[first(findfirst("<name>$name</name>", str)):end]
	vals(tag) = parse.(Float64, split(match(Regex("<$tag>(.*?)</$tag>", "s"), str)[1]))
	return vals("coords"), vals("values")
end
function interpolate((ts,vals), t)
	i = clamp(searchsortedlast(ts, t), 1, length(ts)-1)
	return vals[i] + clamp((t-ts[i])/(ts[i+1]-ts[i]), 0.0, 1.0)*(vals[i+1]-vals[i])
end
const heatpower = map(t->interpolate(readCurve("time_heat_power_line"), t), ts)
bodyforceM(x, matpars, actt) = SVector{2,Float64}(0.0,-9.81)
gravityH(x, matpars, actt) = SVector{2,Float64}(0.0,-9.81)
bodyforceT(x, matpars, actt) = matpars.materialID == 14 ? heatpower[actt] : 0.0
heatflux(x, actt) = 0.11 # from below [W/m²]

### Initial conditions
initialH(x) = -9810.0*x[2] + 786700.0
initialT(x) = -0.04*x[2] + 283.95
function initialσ(x)
	σh = -6.4246e5 + 6.4246e3*x[2]
	return SVector{4,Float64}(σh, -1.7598e6 + 1.759e4*x[2], σh, 0.0)
end

### Dirichlet conditions
inds_sides, inds_bottom = nodesAt(meshM, ["left", "right"]), nodesAt(meshM, "bottom")
dirichletM(ΔU, U, nodes, dofmap, actt) = vcat(dofmap[1,inds_sides], dofmap[2,inds_bottom])
function constantTop(val)
	inds = nodesAt(meshTH, "top")
	return function (ΔU, U, nodes, dofmap, actt)
		dofs = dofmap[1,inds]
		ΔU[dofs] .= val .- U[dofs]
		return dofs
	end
end
inds_desat = sort(unique(reduce(vcat, meshTH.connectivity[meshTH.elemPhysNums .== 12])))
p_desat = map(t->interpolate(readCurve("drift_desat"), t), ts)
topH = constantTop(1e5)
function dirichletH(ΔU, U, nodes, dofmap, actt)
	dofs_top = topH(ΔU, U, nodes, dofmap, actt)
	desaturation || return dofs_top
	dofs = dofmap[1,inds_desat]
	ΔU[dofs] .= p_desat[actt] .- U[dofs]
	return vcat(dofs_top, dofs)
end

### Processes
states = createStates(meshM, nts)
linelasticity = createProcess(LinearElasticity, meshM, states, matpars, nts)
heatconduction = createProcess(HeatConduction, meshTH, states, matpars, nts, dofoffset=ndofs(linelasticity), boundary="bottom", fun_neumann=heatflux)
hydraulics = createProcess(HydraulicFlow, meshTH, states, matpars, nts, dofoffset=ndofs(linelasticity)+ndofs(heatconduction))
dom = Domain((linelasticity,heatconduction,hydraulics), ts, dirichletM=dirichletM, dirichletT=constantTop(281.15), dirichletH=dirichletH,
	initialH=initialH, initialT=initialT, initialσ=initialσ, maxiter=20)

### Solve
@time equilibrium!(dom, nsteps=1) # linear elastic, thus one step is sufficient
@time tsolve!(dom)

### Plot: values on the right along a vertical line through the repository, from the bottom to the surface. The figure 
# starts with the time of the highest temperatures (600 years) or the end of the desaturation (10 years). :ΔT is the
# absolute temperature [K]. difference=true shows the changes relative to the equilibrium, which can be switched in the figure.
if plotting
	year = 365.25*24*3600
	f = showResults(dom, xStart=SVector{2,Float64}(3557.0,-3499.9), xEnd=SVector{2,Float64}(3557.0,69.9), nsamplepoints=300,
		valkeys_line=[:U_2, :σ_avg_1, :σ_avg_2, :ΔT_1, :p_1], valkeys_dom=[[:U, :σ_avg],[:ΔT, :q],[:p, desaturation ? :S_avg : :qH]], 
		startstep=argmin(abs.(ts .- (desaturation ? 9.99 : 600)*year)), fieldrows=true, globalcolormap=false, difference=true)
end
