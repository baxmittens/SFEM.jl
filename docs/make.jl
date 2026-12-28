# Build the documentation: julia --project=docs docs/make.jl
# The start page is docs/build/index.html.
import Pkg
Pkg.instantiate()

using Documenter
using SFEM

makedocs(
	sitename = "SFEM.jl",
	modules = [SFEM],
	checkdocs = :none,
	remotes = nothing,
	format = Documenter.HTML(prettyurls=false, edit_link=nothing, repolink="https://github.com/baxmittens/SFEM.jl"),
	pages = [
		"Home" => "index.md",
		"White paper" => "whitepaper.md",
		"Guide" => "guide.md",
		"Tests and comparisons" => "tests.md",
		"Reference" => "api.md",
	],
)
