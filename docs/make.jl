using Documenter
using Resonax

DocMeta.setdocmeta!(Resonax, :DocTestSetup, :(using Resonax); recursive = true)

makedocs(;
    modules = [Resonax],
    authors = "Sam Bailey <samcbailey90@gmail.com>",
    repo = Documenter.Remotes.GitHub("sam-bailey", "Resonax.jl"),
    sitename = "Resonax.jl",
    format = Documenter.HTML(;
        canonical = "https://sam-bailey.github.io/Resonax.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "Design" => [
            "Overview" => "design/overview.md",
            "Forward model" => "design/forward-model.md",
            "Optimizer" => "design/optimizer.md",
            "Search and inference" => "design/explore-and-inference.md",
            "Why Julia" => "design/why-julia.md",
        ],
        "API Reference" => "api.md",
    ],
    checkdocs = :exports,
)

deploydocs(;
    repo = "github.com/sam-bailey/Resonax.jl",
    devbranch = "main",
    push_preview = true,
)
