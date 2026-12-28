using GLMakie
using LinearAlgebra
using Printf
using StaticArrays
import GeometryBasics
import SFEM.Elements: Tri, globalToLocal
import SFEM.Domains: ProcessDomain

using NearestNeighbors
function elementCoords(xPt::SVector{N,Float64}, pdom, kdtree_faces) where {N}
	ind_face,dist_face = knn(kdtree_faces, xPt, 10)
	shapeFuns,dshapeFuns = pdom.refel.shapeFuns,pdom.refel.dshapeFuns
	for ind in ind_face
		success, ξ = globalToLocal(xPt, pdom.els[ind].nodes, shapeFuns, dshapeFuns)
		if success
			return success, ind, ξ 
		end
	end
	return false, -1, -ones(SVector{N,Float64})
end

function sampleLine2D(xStart, xEnd, nsamplepoints)
	xlength = norm(xEnd-xStart)
	xnormal = (xEnd-xStart)/xlength
	xdist = xlength/(nsamplepoints-1)
	xPts = Vector{SVector{2,Float64}}(undef, nsamplepoints)
	pts = Vector{Float64}(undef, nsamplepoints)
	xPts[1] = xStart
	pts[1] =  0.0
	for i = 2:nsamplepoints
		xPts[i] = xStart + (i-1)*xnormal*xdist
		pts[i] = (i-1)*xdist
	end
	return xPts, pts
end

import DensePolynomials: evaluate
function sampleResult!(valDict, pdom::ProcessDomain{P, Tri{N,M,NIPs,NM}}, xStart, xEnd, nsamplepoints) where {P,N,M,NIPs,NM}
	connectivity = pdom.connectivity
	ntimessteps = length(pdom.postdata.timesteps)
	nodes = pdom.nodes
	shapeFuns,dshapeFuns = pdom.refel.shapeFuns,pdom.refel.dshapeFuns
	kdtree_faces = KDTree(hcat(vcat(map(face->sum(map(faceind->nodes[faceind,1:N], face[1:3]),dims=1)./3, connectivity)...)...))
	xPts, pts = sampleLine2D(xStart, xEnd, nsamplepoints)
	elCoords = Vector{Tuple{Int, SVector{2,Float64}}}(undef, nsamplepoints)
	for (i,xPt) in enumerate(xPts)
		success, elind, ξ = elementCoords(xPt, pdom, kdtree_faces)
		@assert success "$xPt not found in processdomain $(typeof(pdom))"
		elCoords[i] = elind,ξ
	end
	pdatkeys = collect(keys(pdom.postdata.timesteps[1].pdat))
	pdatkeysizes = map(k->size(pdom.postdata.timesteps[1].pdat[k],2), pdatkeys)
	for (k,sizek) in zip(pdatkeys,pdatkeysizes)
		for r in 1:sizek
			valvec = Matrix{Float64}(undef, ntimessteps,nsamplepoints)
			for (i,(elind,ξ)) in enumerate(elCoords)
				for ti in 1:ntimessteps
					if occursin("_avg", string(k))
						elVals = pdom.postdata.timesteps[ti].pdat[k][elind,r]
						valvec[ti,i] = elVals
					else
						elVals = pdom.postdata.timesteps[ti].pdat[k][pdom.els[elind].inds,r]
						Ne = SVector{M,Float64}(ntuple(i->evaluate(shapeFuns[i], ξ), M))
						valvec[ti,i] = transpose(elVals)*Ne
					end
				end
			end
			valDict[Symbol(string(k)*"_$r")] = valvec
		end
	end
	return xPts, pts
end

function plotLine!(gridlayout, valkeys, timeslider, difftoggle, dom, xStart, xEnd, nsamplepoints=50, flipaxes=false)
	valDict = Dict{Symbol, Matrix{Float64}}()
	xPts, pts = sampleResult!(valDict, dom.processes[1], xStart, xEnd, nsamplepoints)
	for pdom in dom.processes[2:end]
		xPts, pts = sampleResult!(valDict, pdom, xStart, xEnd, nsamplepoints)
	end
	for (i,valkey) in enumerate(sort(collect(keys(valDict))∩valkeys))
		ax = Axis(gridlayout[i,1], ylabel=string(valkey))
		allvals = Dict(false=>valDict[valkey], true=>valDict[valkey] .- valDict[valkey][1:1,:])
		vals = map!(Observable{Any}(), timeslider.value, difftoggle.active) do ts, isdiff
			vals = allvals[isdiff][ts,:]
			minval = minimum(allvals[isdiff])
			maxval = maximum(allvals[isdiff])
			diffval = maxval-minval
			if diffval > 1e-6 || isdiff
				if diffval == 0.0
					diffval = 20.0
				end
				if flipaxes
					xlims!(ax, (minval-0.05*diffval, maxval+0.05*diffval))
				else
					ylims!(ax, (minval-0.05*diffval, maxval+0.05*diffval))
				end
			end
			return vals
		end
		if flipaxes
			lines!(ax, vals, pts)
		else
			lines!(ax, pts, vals)
		end
	end
	return nothing
end

# Not used anymore: replaced by getPoints2f
function getXY(pdom,  timeslider, dispslider)
	X = map!(Observable{Any}(), timeslider.value, dispslider.value) do val,val2
		X = pdom.nodes[:,1];
		U = pdom.postdata.timesteps[val].pdat[:U][:,1].*val2
		return X .+ U
	end
	Y = map!(Observable{Any}(), timeslider.value, dispslider.value) do val,val2
		Y = pdom.nodes[:,2];
		U = pdom.postdata.timesteps[val].pdat[:U][:,1].*val2
		return Y .+ U
	end
	return X,Y
end

function getPoints2f(pdom, timeslider, dispslider, difftoggle)
	points = map!(Observable{Any}(), timeslider.value, dispslider.value, difftoggle.active) do val,val2,isdiff
		X = pdom.nodes[:,1];
		Y = pdom.nodes[:,2];
		U1 = similar(X)
		U2 = similar(Y)
		if haskey(pdom.postdata.timesteps[val].pdat, :U)
			U = stepData(pdom, val, :U, isdiff)[:U]
			U1 = U[:,1].*val2
			U2 = U[:,2].*val2
		else
			fill!(U1, 0.0)
			fill!(U2, 0.0)
		end
		return GeometryBasics.Point2f.(X .+ U1, Y .+ U2)	
	end
	return points
end

function plotConnectivity(pdom)
	_conn = pdom.connectivity;
	if length(_conn[1])==6
		conn = Vector{Vector{Int64}}(undef, 4*length(_conn))
		for i = 1:length(_conn)
			ii = 4*(i-1)+1
			conn[ii] = _conn[i][[1,4,6]]
			conn[ii+1] = _conn[i][[4,2,5]]
			conn[ii+2] = _conn[i][[6,5,3]]
			conn[ii+3] = _conn[i][[4,5,6]]
		end
	elseif length(_conn[1])==10
		conn = Vector{Vector{Int64}}(undef, 9*length(_conn))
		for i = 1:length(_conn)
			ii = 9*(i-1)+1
			conn[ii] = _conn[i][[1,4,9]]
			conn[ii+1] = _conn[i][[4,5,10]]
			conn[ii+2] = _conn[i][[5,2,6]]
			conn[ii+3] = _conn[i][[4,10,9]]
			conn[ii+4] = _conn[i][[5,6,10]]
			conn[ii+5] = _conn[i][[9,10,8]]
			conn[ii+6] = _conn[i][[10,6,7]]
			conn[ii+7] = _conn[i][[10,7,8]]
			conn[ii+8] = _conn[i][[8,7,3]]
		end
	else
		conn = _conn
	end
	return conn
end

function _getfield(x,ind)
	if size(x,2) >= ind
		return x[:,ind]
	else
		tmp = similar(x[:,1])
		fill!(tmp,0.0)
		return tmp
	end
end

# von Mises stress from the in-plane deviator (s11, s22, s12) with s33 = -(s11 + s22)
_mises(s) = sqrt(1.5*(s[1]^2 + s[2]^2 + (s[1]+s[2])^2 + 2*s[3]^2))
# equivalent plastic strain from (εpl11, εpl22, γpl12) with εpl33 = -(εpl11 + εpl22)
_εpleq(e) = sqrt(2/3*(e[1]^2 + e[2]^2 + (e[1]+e[2])^2 + e[3]^2/2))

# "norm" of a field: von Mises stress for stresses, equivalent strain for εpl, Euclidean norm otherwise.
# The stresses use the stored deviator, since σ does not contain the out-of-plane component.
function _getnorm(pdat, fieldname)
	if fieldname in (:σ, :σ_eq)
		return map(_mises, eachrow(pdat[:σ_eq]))
	elseif fieldname in (:σ_avg, :σ_eq_avg)
		return map(_mises, eachrow(pdat[:σ_eq_avg]))
	elseif fieldname == :εpl
		return map(_εpleq, eachrow(pdat[:εpl]))
	else
		return map(norm, eachrow(pdat[fieldname]))
	end
end

# Results of time step ti which are necessary to plot fieldname. With isdiff=true, those of the first time step (the 
# equilibrium) are subtracted. The norm is then the norm of the difference and not the difference of the norms.
function stepData(pdom, ti, fieldname, isdiff)
	pdat = pdom.postdata.timesteps[ti].pdat
	isdiff || return pdat
	pdat1 = pdom.postdata.timesteps[1].pdat
	return Dict(k=>pdat[k].-pdat1[k] for k in (fieldname, :σ_eq, :σ_eq_avg) if haskey(pdat, k))
end

function plotField!(gridlayout, pdom, fieldname::Symbol, points, conn, timeslider, difftoggle, fieldmenu, global_colormap, colormap=reverse(cgrad(:RdBu)))
	compdict = Dict("_1/xx"=>x->_getfield(x[fieldname],1), "_2/yy"=>x->_getfield(x[fieldname],2), "_3/xy"=>x->_getfield(x[fieldname],3), "norm"=>x->_getnorm(x,fieldname))
	globalcolormapdict = Dict{Tuple{String,Bool},Any}() # color range over all time steps, computed when it is needed
	function globalrange(k, isdiff)
		fun = compdict[k]
		minmax = map(ti->extrema(fun(stepData(pdom, ti, fieldname, isdiff))), 1:length(pdom.postdata.timesteps))
		minval,maxval = minimum(first, minmax),maximum(last, minmax)
		if isapprox(minval,maxval, atol=(fieldname == :qH ? 1e-20 : 1e-8)) # fluid fluxes [m/s] are very small
			return (minval-1,maxval+1)
		else
			return (minval,maxval)
		end
	end
	postData = map!(Observable{Any}(), fieldmenu.selection, timeslider.value, difftoggle.active) do field,ti,isdiff
		return compdict[field](stepData(pdom, ti, fieldname, isdiff))
	end
	ax = Axis(gridlayout[1,1], autolimitaspect = 1, title=string(fieldname))
	cr = map!(Observable{Any}(), fieldmenu.selection, global_colormap, difftoggle.active) do field, gclrm, isdiff
		if gclrm
			return get!(()->globalrange(field, isdiff), globalcolormapdict, (field,isdiff))
		else
			Makie.automatic
		end
	end
	if occursin("_avg", string(fieldname))
		# element-wise values: duplicate the vertices of each triangle, so that colors are not interpolated
		inds = reduce(vcat, conn)
		nsub = length(conn) ÷ pdom.nels # subtriangles per element
		meshpoints = map!(p->p[inds], Observable{Any}(), points)
		meshfaces = collect(reshape(1:length(inds),3,:)')
		meshcolor = map!(vals->repeat(vals, inner=3*nsub), Observable{Any}(), postData)
	else
		meshpoints, meshfaces, meshcolor = points, hcat(conn...)', postData
	end
	tch = mesh!(ax, meshpoints, meshfaces, color=meshcolor, colormap=colormap, shading=false, colorrange=cr)
	Colorbar(gridlayout[1,2], tch, tickformat=vals->[@sprintf("%.2e", val) for val in vals])
	return ax
end


# Figure with all results of a domain: fields on the left, values along the line xStart ... xEnd on the right.
# valkeys_dom contains the fields of each process. They are plotted in one column per process or, with
# fieldrows=true, in one row per process. With flipaxes=true, the position on the line is the vertical axis.
# startstep is the time step shown at first. globalcolormap=true: the same color range for all time steps (can be switched
# in the figure). difference=true: the results of the first time step, i.e. the equilibrium after equilibrium!, are subtracted
# from all results (can be switched in the figure).
function plotResults(dom; xStart, xEnd, nsamplepoints=500, 
	valkeys_line=[:U_1, :U_2, :σ_1, :σ_2, :σ_3, :ΔT_1, :εpl_1, :εpl_2, :εpl_3], 
	valkeys_dom=[[:U, :σ, :σ_avg, :εpl, :σ_eq],[:ΔT, :q]], flipaxes=true, fieldrows=false, startstep=length(dom.timesteps), globalcolormap=true, difference=false)
	ts = dom.timesteps
	f = Figure(size=(1600,900))
	controlview = f[1,1] = GridLayout()
	controlsubview = controlview[2,1] = GridLayout()
	fieldmenu = Menu(controlsubview[1,1], options=["_1/xx", "_2/yy", "_3/xy", "norm"])
	Label(controlsubview[1,2], text="global colormap:")
	toggleclrmp = Toggle(controlsubview[1,3], active = globalcolormap)
	Label(controlsubview[1,4], text="show mesh:")
	togglemesh = Toggle(controlsubview[1,5], active = false)
	Label(controlsubview[1,8], text=isempty(dom.mma.Ueq) ? "minus first step:" : "minus equilibrium:")
	togglediff = Toggle(controlsubview[1,9], active = difference)
	plotview = f[2,1] = GridLayout()
	lineplotview = plotview[1,2] = GridLayout()
	domplotview = plotview[1,1] = GridLayout()
	if !fieldrows
		colsize!(plotview, 1, Relative(4/5))
	end
	timeslider = Slider(controlview[1,1], range = 1:length(ts), startvalue=startstep, update_while_dragging=false)
	dispmult = Slider(controlsubview[1,6], range = [1,10,100,1000,2000,5000,10000,20000], startvalue=1, update_while_dragging=false)
	timetext = map!(Observable{Any}(), timeslider.value) do i
		return string(round(ts[i]/60/60/24/365.25,digits=2))
	end
	dispmultslidertext = map!(Observable{Any}(), dispmult.value) do val
		return "disp. mult.=$val"
	end
	Label(controlview[1,2], text=timetext)
	Label(controlsubview[1,7], text=dispmultslidertext)
	plotLine!(lineplotview, valkeys_line, timeslider, togglediff, dom, xStart, xEnd, nsamplepoints, flipaxes)
	points = map(pdom->getPoints2f(pdom, timeslider, dispmult, togglediff), dom.processes)
	axhandles = Dict{Symbol, Any}()
	for (i,(pdom,valkeys)) in enumerate(zip(dom.processes, valkeys_dom))
		plotconn = plotConnectivity(pdom)
		for (j,valk) in enumerate(valkeys)
			gridpos = fieldrows ? domplotview[i,j] : domplotview[j,i]
			axhandles[valk] = plotField!(gridpos, pdom, valk, points[i], plotconn, timeslider, togglediff, fieldmenu, toggleclrmp.active)
		end
	end
	faces = [GeometryBasics.TriangleFace(conn[1], conn[2], conn[3]) for conn in dom.processes[1].connectivity]
	meshobs = map!(Observable{Any}(), points[1]) do p
		GeometryBasics.Mesh(p, faces)
	end
	meshax = axhandles[haskey(axhandles, :U) ? :U : first(valkeys_dom[1])]
	wireframe!(meshax, meshobs, color = (:black, 0.75), linewidth = 0.5, transparency = true, visible=togglemesh.active)
	return f
end

# Not used anymore: plotField! duplicates the vertices itself
function facecolor(vertices,faces,facecolors)
	v = zeros(size(faces,1)*3,2)
	f = zeros(Int, size(faces))
	fc = zeros(size(v,1))
	for i in 1:size(faces,1)
		face = faces[i,:]
		verts = vertices[face,:]
		j = 3*(i-1)+1
		f[i,:] = [j,j+1,j+2]
		v[j:j+2,:] .= verts
		fc[j:j+2] .= facecolors[i]
	end
	return v,f,fc
end
#vertices = pdom.nodes[:,1:2]
#faces = hcat(_conn...)'[:,1:3]
#facecolors = pdom.postdata.timesteps[end].pdat[:σ_avg][:,1]
#v,fa,fc = facecolor(vertices,faces,facecolors)
