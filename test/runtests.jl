using Test
using Resonax

const FIXTURES_DIR = joinpath(@__DIR__, "fixtures")

const AZURE2_CASES = [
    "12c_pg",
    "12c_pg_elastic_fit",
    "14n_p",
    "fold_multi_pair",
    "fold_n12c",
    "fold_p14n",
    "inelastic_fit",
    "multi_pair_synthetic",
]

@testset "Resonax.jl Phase 0 & Fixtures" begin
    @testset "Module load" begin
        @test Resonax isa Module
    end

    @testset "Fixture directories" begin
        for subdir in ("azure2", "coulomb", "ci_roundoff", "f18_thesis")
            @test isdir(joinpath(FIXTURES_DIR, subdir))
        end
    end

    @testset "AZURE2 fixtures" begin
        azure2_root = joinpath(FIXTURES_DIR, "azure2")
        for case_name in AZURE2_CASES
            case_dir = joinpath(azure2_root, case_name)
            @test isdir(case_dir)

            azr_path = joinpath(case_dir, "$(case_name).azr")
            manifest_path = joinpath(case_dir, "manifest.json")
            output_dir = joinpath(case_dir, "output")

            @test isfile(azr_path) && filesize(azr_path) > 0
            @test isfile(manifest_path) && filesize(manifest_path) > 0
            @test isdir(output_dir) && !isempty(readdir(output_dir))
        end
    end

    @testset "Reference files" begin
        required_files = [
            joinpath("coulomb", "test.in"),
            joinpath("coulomb", "test-coulcc.out"),
            joinpath("coulomb", "NOTICE.md"),
            joinpath("ci_roundoff", "runner.json"),
            joinpath("ci_roundoff", "measurements.json"),
            joinpath("f18_thesis", "datasets.json"),
            joinpath("f18_thesis", "thesis_table_d1.csv"),
            joinpath("f18_thesis", "reproduction.json"),
        ]
        for rel_path in required_files
            full_path = joinpath(FIXTURES_DIR, rel_path)
            @test isfile(full_path) && filesize(full_path) > 0
        end
    end
end

include("route_a.jl")
include("test_types_and_data.jl")
include("identities/test_coulomb_identities.jl")
include("oracle/test_coulomb_reference.jl")
include("identities/test_angular_coupling_identities.jl")
include("test_spec_experiment_and_fold.jl")
include("test_brune_and_observed.jl")
include("identities/test_rmatrix_identities.jl")
include("identities/test_collision_identities.jl")
include("test_forward_and_fold_identities.jl")
include("oracle/test_azure2_forward_gates.jl")
include("test_problem.jl")
include("test_sector_derivatives.jl")
include("test_fit.jl")
