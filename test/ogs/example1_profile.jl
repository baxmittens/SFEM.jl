# Profile the first time steps of example1.jl and show the flame graph with ProfileView.
#   julia -t 1 -i example1_profile.jl
# One thread is easier to read: with several threads, waiting threads appear in the graph, too.
# In the graph, the width is the time. Red marks dynamic dispatch (unknown types), orange the garbage collection.
using Profile, ProfileView

nprofile = 2 # number of time steps
nrepeat = 10 # repetitions of these steps, one run is too short for a detailed profile

# Example1 with the first time steps only, without solving and plotting
src = read(joinpath(@__DIR__, "example1.jl"), String)
for (old,new) in ("plotting = true"=>"plotting = false", "nts = length(ts)"=>"ts = ts[1:nprofile+1]\nnts = length(ts)", "@time tsolve!(dom)"=>"")
	@assert occursin(old, src) "example1.jl does not contain: $old"
	global src = replace(src, old=>new, count=1)
end
include_string(Main, src, joinpath(@__DIR__, "example1.jl"))

tsolve!(dom) # compiles everything. tsolve! always starts from the equilibrium again
Profile.init(n=10^7, delay=2e-4)
Profile.clear()
@profile foreach(_->tsolve!(dom), 1:nrepeat)
ProfileView.view()
