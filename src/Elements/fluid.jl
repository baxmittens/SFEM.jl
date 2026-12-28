# Pore fluid: density, saturation (van Genuchten) and relative permeability (Mualem) with their derivatives.
#
# The pressure p is positive in compression, p < 0 is suction. Richards assumption: the gas pressure is constant and
# the reference for p. With vG_m = 0 (default) the pores are always saturated, with β_wp = β_wT = 0 (default) the 
# density of the fluid is constant.

# Saturation S and relative permeability kr with their derivatives with respect to p
@inline function saturation(mp, p)
	if mp.vG_m <= 0.0 || p >= 0.0
		return (S=(mp.vG_m > 0.0 ? mp.S_max : 1.0), S_p=0.0, kr=1.0, kr_p=0.0)
	end
	m = mp.vG_m
	n = 1/(1-m)
	pc = -p
	x = (pc/mp.vG_p)^n
	x_pc = n*x/pc
	y = x/(1+x) # = 1-Se^(1/m), without cancellation close to saturation
	Se = (1+x)^(-m)
	Se_pc = -m*Se/(1+x)*x_pc
	v = 1-y^m
	v_pc = -m*y^m/(x*(1+x))*x_pc
	kr = sqrt(Se)*v^2
	kr_pc = 0.5*Se_pc/sqrt(Se)*v^2 + 2*sqrt(Se)*v*v_pc
	if kr <= mp.kr_min
		kr,kr_pc = mp.kr_min,0.0
	end
	return (S=mp.S_res+(mp.S_max-mp.S_res)*Se, S_p=-(mp.S_max-mp.S_res)*Se_pc, kr=kr, kr_p=-kr_pc)
end

# Pressure acting on the solid phase, χ*p with Bishop's parameter χ = S^χ_S, and its derivative. 
# χ_S = Inf: no action of suction
@inline function porePressure(mp, p)
	(; S,S_p) = saturation(mp, p)
	if S >= 1.0
		return p, 1.0
	elseif isinf(mp.χ_S)
		return 0.0, 0.0
	end
	χ = S^mp.χ_S
	return χ*p, χ + p*mp.χ_S*χ/S*S_p
end

# State of the fluid at an integration point. r is the density of the fluid relative to mp.ϱ_w.
@inline function fluidState(ip)
	mp = ip.matpars
	# without the corresponding process, the density belongs to the reference values
	Δp = haskey(ip, :𝐍p) ? ip.p-mp.p_w0 : 0.0
	ΔT = haskey(ip, :𝐍T) ? ip.ΔT-mp.T_w0 : 0.0
	r = 1.0 + mp.β_wp*Δp - mp.β_wT*ΔT
	p_s,p_s_p = porePressure(mp, ip.p)
	return merge(saturation(mp, ip.p), (r=r, r_p=mp.β_wp, r_T=-mp.β_wT, p_s=p_s-porePressure(mp, ip.p_ref)[1], p_s_p=p_s_p))
end

# Density, heat capacity and thermal conductivity of the medium. mp contains the values for full saturation and the 
# reference density of the fluid. The gas is neglected.
@inline density(ip) = ip.matpars.ϱ - ip.matpars.φ*ip.matpars.ϱ_w*(1.0-ip.S*ip.r)
@inline heatCapacity(ip) = ip.matpars.ϱ*ip.matpars.c_p - ip.matpars.φ*ip.matpars.ϱ_w*ip.matpars.c_w*(1.0-ip.S*ip.r)
@inline dryConductivity(ip) = ip.matpars.φ*ip.matpars.λ_w*(1.0-ip.S)
