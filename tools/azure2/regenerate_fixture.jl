# Regenerate one AZURE2 fixture from its generate.json.
#
# Usage (needs Docker):
#   julia --project=. tools/azure2/regenerate_fixture.jl test/fixtures/azure2/<case>
#
# generate.json gives the AZURE2 menu choice (1 = segments with data, 3 = segments
# without data), "use_brune", and "full_precision" (use the 15-digit image). AZURE2
# always runs with --gsl-coul: its native Coulomb code crashes on these inputs.
# The script replaces output/ and writes manifest.json. It keeps the "notes" of an
# existing manifest. Regenerate only on purpose: a changed fixture changes the gates.

using Dates
using JSON
using SHA

function main(case_dir::AbstractString)
    case_dir = abspath(case_dir)
    case = basename(case_dir)
    azr = joinpath(case_dir, "$(case).azr")
    isfile(azr) || error("missing $(azr)")
    gen = JSON.parsefile(joinpath(case_dir, "generate.json"))
    choice = Int(gen["choice"])
    use_brune = Bool(gen["use_brune"])
    full_precision = Bool(get(gen, "full_precision", false))

    flags = ["--no-gui", "--no-readline", "--gsl-coul"]
    use_brune && push!(flags, "--use-brune")
    out_dir = joinpath(case_dir, "output")
    rm(out_dir; recursive = true, force = true)
    mkpath(out_dir)

    runner = joinpath(@__DIR__, "run-azure2")
    image = full_precision ? "azure2-full-precision" : "azure2"
    cmd = addenv(Cmd(`$(runner) $(case).azr $(flags)`; dir = case_dir), "AZURE2_IMAGE" => image)
    run(pipeline(cmd; stdin = IOBuffer("$(choice)\n\n\n"), stdout = devnull))

    manifest_path = joinpath(case_dir, "manifest.json")
    old = isfile(manifest_path) ? JSON.parsefile(manifest_path) : Dict{String, Any}()
    dockerfile = read(joinpath(@__DIR__, "..", "..", "containers", "azure2.Dockerfile"), String)
    digest = match(r"@(sha256:[0-9a-f]{64})", dockerfile)[1]
    manifest = Dict{String, Any}(
        "provenance" => Dict(
            "calculation_choice" => choice,
            "full_precision" => full_precision,
            "generated_at" => string(now(UTC)) * "+00:00",
            "image_digest" => digest,
            "input_filename" => basename(azr),
            "input_sha256" => bytes2hex(sha256(read(azr))),
            "use_brune" => use_brune,
            "use_gsl" => true,
        ),
    )
    chi_path = joinpath(out_dir, "chiSquared.out")
    if isfile(chi_path)
        by_segment = Float64[]
        total = nothing
        for line in eachline(chi_path)
            fields = split(line, ',')
            if length(fields) >= 2 && occursin(r"^\d+$", strip(fields[1]))
                push!(by_segment, parse(Float64, fields[2]))
            elseif (m = match(r"Total-Chi-Squared:\s*(\S+)", line)) !== nothing
                total = parse(Float64, m[1])
            end
        end
        manifest["result"] = Dict("chi_squared_by_segment" => by_segment, "chi_squared_total" => total)
    end
    haskey(old, "notes") && (manifest["notes"] = old["notes"])
    open(manifest_path, "w") do io
        JSON.print(io, manifest, 2)
    end
    println("regenerated $(case) (image $(image))")
    return nothing
end

length(ARGS) == 1 || error("usage: regenerate_fixture.jl <case_dir>")
main(ARGS[1])
