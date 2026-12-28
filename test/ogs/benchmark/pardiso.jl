# PARDISO of the MKL instead of UMFPACK. Only for the benchmark: replaces solveSystem! of SFEM in this process.
# As with UMFPACK, the analysis is done once and the numerical factorization in each iteration.
import Pardiso
import LinearAlgebra: mul!
using SparseArrays
import SFEM.Domains
import SFEM.Domains: Domain, subMatrix, update!

Pardiso.mkl_is_available() || error("MKL is not available on this computer")

mutable struct PardisoLU
	ps::Pardiso.MKLPardisoSolver
	A::SparseMatrixCSC{Float64,Int} # its values are updated in place
	x::Vector{Float64}
end
const pardisoLU = PardisoLU[]

function phase!(lu::PardisoLU, phase, b)
	Pardiso.set_phase!(lu.ps, phase)
	Pardiso.pardiso(lu.ps, lu.x, lu.A, b)
	return nothing
end

function PardisoLU(A, b, nthreads)
	ps = Pardiso.MKLPardisoSolver()
	Pardiso.set_matrixtype!(ps, Pardiso.REAL_NONSYM)
	Pardiso.pardisoinit(ps)
	Pardiso.fix_iparm!(ps, :N) # the matrix is stored by columns
	Pardiso.set_nprocs!(ps, nthreads)
	lu = PardisoLU(ps, A, zeros(length(b)))
	phase!(lu, Pardiso.ANALYSIS, b)
	return lu
end

function Domains.solveSystem!(dom::Domain)
	ucmap,cmap = dom.ucmap, dom.cmap
	t1 = time()
	Kglob = first(dom.mma.Kglob)
	F,ΔU,U,Ftmp = dom.mma.F,dom.mma.ΔU,dom.mma.U,dom.mma.Ftmp
	Ksub = dom.mma.Ksub
	if isempty(Ksub)
		push!(Ksub, subMatrix(Kglob, ucmap, ucmap), subMatrix(Kglob, ucmap, cmap))
		if !isempty(pardisoLU)
			lu = pop!(pardisoLU)
			phase!(lu, Pardiso.RELEASE_ALL, lu.x)
		end
	else
		foreach(sub->update!(sub, Kglob), Ksub)
	end
	mul!(Ftmp, Ksub[2].K, ΔU[cmap])
	Ftmp .= F[ucmap] .- Ftmp
	isempty(pardisoLU) && push!(pardisoLU, PardisoLU(Ksub[1].K, Ftmp, solverthreads))
	lu = first(pardisoLU)
	phase!(lu, Pardiso.NUM_FACT, Ftmp)
	phase!(lu, Pardiso.SOLVE_ITERATIVE_REFINE, Ftmp)
	ΔU[ucmap] .= lu.x
	println("Solving the linear system took $(round(time()-t1,digits=8)) seconds")
	U .+= ΔU
	return nothing
end
