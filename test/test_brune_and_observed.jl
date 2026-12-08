using ForwardDiff
using LinearAlgebra
using Resonax
using Test

const _OBS_PROTON = Particle("p", 1, 938.272, "1/2+")
const _OBS_C12 = Particle("12C", 6, 11177.9, "0+")
const _OBS_C12_2P = Particle("12C(2+)", 6, 11177.9, "2+")
const _OBS_SEP = 1.94351
const _OBS_S = ReactionChannel("s", ChannelPair(_OBS_PROTON, _OBS_C12), 0, "1/2")
const _OBS_P = ReactionChannel("p", ChannelPair(_OBS_PROTON, _OBS_C12), 1, "1/2")
const _OBS_INEL = ReactionChannel(
    "p'",
    ChannelPair(_OBS_PROTON, _OBS_C12_2P; separation_energy_mev = _OBS_SEP + 4.43982),
    1,
    "3/2",
)

function _obs_reaction(levels; conditions = nothing, channels = [_OBS_S, _OBS_P], backgrounds = Background[])
    return Reaction(3.6, _OBS_SEP; channels = channels, levels = levels, boundary_conditions = conditions, backgrounds = backgrounds)
end

function _barker_transform(rxn::Reaction, delta::Float64)
    new_lvls = Level[]
    conds = BoundaryConditions()
    bcs = rxn.boundary_conditions::BoundaryConditions
    for sec in reaction_sectors(rxn)
        jpi = format_jpi(sec.jpi)
        labels = String[c.label for c in sec.channels]
        e = Float64[lvl.energy_mev for lvl in sec.levels]
        g = Float64[(lvl.widths[lab]::Amplitude).value_mev_sqrt for lab in labels, lvl in sec.levels]
        # B -> B + delta keeps the level matrix if e -> e - delta * g' g (levels x levels).
        m = Matrix{Float64}(Diagonal(e)) .- delta .* (transpose(g) * g)
        eig = eigen(Symmetric(0.5 .* (m .+ transpose(m))))
        e2 = eig.values
        o = eig.vectors
        g2 = g * o
        for k in eachindex(e2)
            w = Dict{String, Width}(lab => Amplitude(g2[c, k]) for (c, lab) in enumerate(labels))
            push!(new_lvls, Level(jpi, e2[k], w))
        end
        for lab in labels
            conds[(jpi, lab)] = bcs[(jpi, lab)] + delta
        end
    end
    return Reaction(
        rxn.channel_radius_fm, rxn.separation_energy_mev;
        channels = rxn.channels, levels = new_lvls, boundary_conditions = conds, parameters = rxn.parameters, backgrounds = rxn.backgrounds
    )
end

@testset "Brune transformations, observed levels, and brune_log_det" begin
    @testset "Single level at B = S(E) is its own observed level" begin
        energy = _OBS_SEP + 1.5
        gamma = 0.3
        rxn0 = _obs_reaction([Level("1/2+", energy, Dict("s" => Amplitude(gamma)))])
        s, p = shift_and_penetrability(rxn0, "s", energy)
        rxn = _obs_reaction([Level("1/2+", energy, Dict("s" => Amplitude(gamma)))]; conditions = Dict(("1/2+", "s") => s))
        lvls = observed_levels(rxn)
        @test length(lvls) == 1
        lvl = lvls[1]
        @test lvl.converged
        @test isapprox(lvl.energy_mev, energy; atol = 1.0e-10)
        @test isapprox(abs(lvl.amplitudes["s"]), gamma; rtol = 1.0e-12)
        h = 1.0e-4
        slope = (shift_and_penetrability(rxn, "s", energy + h)[1] - shift_and_penetrability(rxn, "s", energy - h)[1]) / (2.0 * h)
        expected = 2.0 * p * gamma^2 / (1.0 + gamma^2 * slope) * 1.0e3
        @test isapprox(lvl.widths_kev["s"], expected; rtol = 1.0e-10)
        @test isapprox(lvl.total_width_kev, expected; rtol = 1.0e-10)
        @test isapprox(total_width_kev(lvl), expected; rtol = 1.0e-10)
    end

    @testset "Observed levels are invariant under Barker Bc transformation" begin
        levels = [
            Level("1/2+", _OBS_SEP + 1.2, Dict("s" => Amplitude(0.8))),
            Level("1/2+", _OBS_SEP + 1.9, Dict("s" => Amplitude(-0.15))),
            Level("1/2-", _OBS_SEP + 2.5, Dict("p" => Amplitude(0.4))),
        ]
        rxn = _obs_reaction(levels; conditions = Dict(("1/2+", "s") => -0.3, ("1/2-", "p") => -0.7))
        before = observed_levels(rxn)
        rxn_b = _barker_transform(rxn, 0.4)
        after = observed_levels(rxn_b)
        @test length(before) == length(after) == 3
        for (a, b) in zip(before, after)
            @test a.converged && b.converged
            @test isapprox(b.energy_mev, a.energy_mev; atol = 1.0e-9)
            @test isapprox(b.total_width_kev, a.total_width_kev; rtol = 1.0e-7)
            k1 = first(keys(b.amplitudes))
            @test isapprox(abs(b.amplitudes[k1]), abs(a.amplitudes[k1]); rtol = 1.0e-7)
        end

        # Cross section also invariant under Barker Bc transformation.
        e_grid = collect(range(0.5, 3.0; length = 25))
        @test isapprox(cross_section(rxn, e_grid, 120.0), cross_section(rxn_b, e_grid, 120.0); rtol = 1.0e-12)
    end

    @testset "Closed channel width is nothing and decouples zero levels" begin
        energy = _OBS_SEP + 3.0
        rxn = _obs_reaction(
            [Level("1/2-", energy, Dict("p" => Gamma(40.0), "p'" => Amplitude(0.5)))];
            channels = [_OBS_S, _OBS_P, _OBS_INEL],
        )
        lvl = only(observed_levels(rxn))
        @test lvl.converged
        @test lvl.widths_kev["p'"] === nothing
        @test lvl.widths_kev["p"] !== nothing && lvl.widths_kev["p"] > 0.0
        @test lvl.total_width_kev == lvl.widths_kev["p"]

        levels = [
            Level("1/2+", _OBS_SEP + 1.5, Dict("s" => Amplitude(0.0))),
            Level("1/2+", _OBS_SEP + 2.0, Dict("s" => Amplitude(0.3))),
            Level("1/2-", _OBS_SEP + 2.5, Dict("p" => Amplitude(0.0))),
        ]
        rxn_zero = _obs_reaction(
            levels;
            conditions = Dict(("1/2+", "s") => 0.0, ("1/2-", "p") => 0.0),
            backgrounds = [Background("1/2+", ["s"], fill(0.15, 1, 1))],
        )
        obs = observed_levels(rxn_zero)
        @test [o.index for o in obs] == [2]
        @test obs[1].kind === :resonance
        @test obs[1].formal_energy_mev == _OBS_SEP + 2.0
    end

    @testset "to_observed and to_formal round-trip with smooth backgrounds" begin
        bg_const = Background("1/2+", ["s"], fill(0.2, 1, 1); reference_energy_mev = _OBS_SEP + 1.5)
        bg_lin = Background("1/2+", ["s"], fill(0.15, 1, 1); r1 = [0.08], reference_energy_mev = _OBS_SEP + 1.5)
        levels = [
            Level("1/2+", _OBS_SEP + 1.2, Dict("s" => Amplitude(0.6))),
            Level("1/2+", _OBS_SEP + 2.1, Dict("s" => Amplitude(-0.25))),
        ]
        energies = collect(range(0.5, 2.8; length = 30))
        for bg in (bg_const, bg_lin)
            base = _obs_reaction(levels; conditions = Dict(("1/2+", "s") => -0.3), backgrounds = [bg])
            obs = to_observed(base)
            back = to_formal(obs)
            @test isapprox(cross_section(obs, energies, 120.0), cross_section(base, energies, 120.0); rtol = 1.0e-9)
            @test isapprox(cross_section(back, energies, 120.0), cross_section(base, energies, 120.0); rtol = 1.0e-9)
            before = observed_levels(base)
            after = observed_levels(obs)
            @test length(before) == length(after) == 2
            for (a, b) in zip(before, after)
                @test a.converged && b.converged
                @test isapprox(b.energy_mev, a.energy_mev; atol = 1.0e-9)
                @test isapprox(b.total_width_kev, a.total_width_kev; rtol = 1.0e-7)
            end
        end
    end

    @testset "brune_log_det AD first and second derivatives and NaN guard" begin
        rxn = Reaction(
            3.6,
            _OBS_SEP;
            channels = [_OBS_S, _OBS_P],
            levels = [
                Level("1/2+", _OBS_SEP + 1.2, Dict("s" => Amplitude(0.5))),
                Level("1/2+", _OBS_SEP + 2.2, Dict("s" => Amplitude(-0.3))),
            ],
            parameters = :observed,
        )
        spec, params0 = compile_reaction(rxn; energy_range_mev = (0.5, 3.0))
        val = brune_log_det(spec, params0)
        @test isfinite(val)

        # First and second ForwardDiff derivatives vs central finite differences.
        function f_ld(theta)
            T = eltype(theta)
            s1 = SectorParams{T}(theta[1:2], reshape(theta[3:4], 1, 2), T[], T[], true)
            return brune_log_det(spec, Params([s1]))
        end
        x0 = vcat(params0.sectors[1].energies_mev, vec(params0.sectors[1].gammas))
        v0 = [0.25, -0.3, 0.4, -0.2]
        grad_ad = ForwardDiff.gradient(f_ld, x0)
        eps1 = 1.0e-6
        grad_fd = [(f_ld(x0 .+ eps1 .* I[1:4, i]) - f_ld(x0 .- eps1 .* I[1:4, i])) / (2.0 * eps1) for i in 1:4]
        @test isapprox(grad_ad, grad_fd; rtol = 1.0e-6, atol = 1.0e-8)

        t_d = ForwardDiff.Dual{Nothing}(0.0, 1.0)
        hvp_ad = [ForwardDiff.partials(g, 1) for g in ForwardDiff.gradient(f_ld, x0 .+ t_d .* v0)]
        hvp_fd = (ForwardDiff.gradient(f_ld, x0 .+ eps1 .* v0) .- ForwardDiff.gradient(f_ld, x0 .- eps1 .* v0)) ./ (2.0 * eps1)
        @test isapprox(hvp_ad, hvp_fd; rtol = 1.0e-6, atol = 1.0e-8)

        # Excessive amplitude violates positive definiteness of N -> returns NaN cleanly.
        bad_sec = SectorParams(params0.sectors[1].energies_mev, fill(10.0, 1, 2), Float64[], Float64[], true)
        @test isnan(brune_log_det(spec, Params([bad_sec])))
    end
end
