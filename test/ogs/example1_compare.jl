# Compare example1.jl with the results of OGS on the complete mesh and write both and their differences to vtu files.
#   include("example1.jl"); include("example1_compare.jl")
# Needs XDMFFileHandler and the results of OGS, in Example1/run: ogs -o out_full 00_test_THM.prj
#   - difference = SFEM - OGS
#   - displacements since t = 0, since OGS also contains those of the steps before
import XDMFFileHandler
using Printf
@isdefined(dom) || include("example1.jl")

ogsdir = joinpath(rundir, desaturation ? "out_desat" : "out_full")
vtudir = joinpath(ogsdir, "compare")

### Results of OGS (component, node or element, time)
xdmffile = joinpath(ogsdir, only(filter(endswith(".xdmf"), readdir(ogsdir))))
xdmf = XDMFFileHandler.XDMF3File(xdmffile, true)
times = [parse(Float64, m[1]) for m in eachmatch(r"Time Value=\"([^\"]*)\"", read(xdmffile, String))]
@assert isapprox(xdmf.udata["geometry"][1:2,:,1]', meshM.nodes[:,1:2], atol=1e-6) "the results of OGS belong to another mesh"
ogsU, ogsT, ogsp, ogsσ = xdmf["displacement"], xdmf["temperature_interpolated"], xdmf["pressure_interpolated"], xdmf["sigma_avg"]
i0 = findfirst(t->abs(t) < 1.0, times)

### Results of SFEM. T and p are linear and thus also known at the nodes on the edges
result(pdom, step, key) = pdom.postdata.timesteps[step].pdat[key]
function onMeshM(vals)
	res = zeros(size(meshM.nodes,1))
	for (c6,c3) in zip(meshM.connectivity, meshTH.connectivity)
		v = vals[c3]
		res[c6] .= (v[1], v[2], v[3], (v[1]+v[2])/2, (v[2]+v[3])/2, (v[3]+v[1])/2)
	end
	return res
end

### Comparison
mkpath(vtudir)
year = 365.25*24*3600
relstr(diff, ref) = sum(abs2, ref) < 1e-10 ? "-" : @sprintf("%.1e", sqrt(sum(abs2, diff)/sum(abs2, ref))) # "-": no change yet
println("largest differences SFEM - OGS, in parentheses: relative to the norm of the field of OGS (T: of its change since t = 0)")
@printf("%12s | %-21s | %-21s | %-21s | %-21s\n", "t [a]", "u [m]", "T [K]", "p [Pa]", "σ [Pa]")
vtutimes, vtufiles = Float64[], String[]
for (i,t) in enumerate(times)
	step = findfirst(ti->isapprox(ti, t, rtol=1e-9, atol=1.0), ts)
	(t < -1.0 || isnothing(step)) && continue
	ogs = (u=ogsU[:,:,i]'.-ogsU[:,:,i0]', T=ogsT[:,i], p=ogsp[:,i], σ=ogsσ[[1,2,4],:,i]') # xx, yy, xy
	sfem = (u=result(linelasticity,step,:U), T=onMeshM(result(heatconduction,step,:ΔT)), p=onMeshM(result(hydraulics,step,:p)), σ=result(linelasticity,step,:σ_avg))
	diffs = map((a,b)->Matrix{Float64}(reshape(a.-b, size(a,1), :)), sfem, ogs)
	refs = merge(ogs, (T=ogs.T.-ogsT[:,i0],))
	str = [@sprintf("%.3e (%s)", maximum(abs,d), relstr(d,r)) for (d,r) in zip(diffs,refs)]
	@printf("%12.5g | %-21s | %-21s | %-21s | %-21s\n", t/year, str...)
	fields(names) = [name*"_"*suffix=>Matrix{Float64}(reshape(vals[key],size(vals[key],1),:)) for (key,name) in names for (suffix,vals) in (("SFEM",sfem),("OGS",ogs),("difference",diffs))]
	file = @sprintf("compare_%03d.vtu", length(vtufiles))
	writeVTU(joinpath(vtudir, file), meshM, pointdata=fields((:u=>"displacement", :T=>"temperature", :p=>"pressure")),
		celldata=vcat(fields((:σ=>"sigma_avg",)), "MaterialIDs"=>Int32.(meshM.elemPhysNums)))
	push!(vtutimes, t)
	push!(vtufiles, file)
end
writePVD(joinpath(vtudir, "compare.pvd"), vtutimes, vtufiles)
println("written to $vtudir")
