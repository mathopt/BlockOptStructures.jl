using Documenter, BlockOptStructures

makedocs(;
    sitename = "BlockOptStructures.jl",
    repo = Remotes.GitHub("mathopt", "BlockOptStructures.jl"),
    modules = [BlockOptStructures],
    pages = [
        "Home" => "index.md",
        "Representation" => "representation.md",
        "Clustering" => "clustering.md",
        "Corleone" => "corleone.md",
        "Generic consumers" => "consumers.md",
        "Other solvers" => "solvers.md",
        "API" => "api.md",
    ],
    checkdocs = :exports,
    warnonly = [:missing_docs],
)

deploydocs(;
    repo = "github.com/mathopt/BlockOptStructures.jl.git",
    devbranch = "main",
    push_preview = false,
)
