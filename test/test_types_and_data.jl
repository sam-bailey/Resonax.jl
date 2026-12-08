using Test
using Resonax

@testset "Units and Conventions" begin
    @test HBAR_C_MEV_FM ≈ 197.3269804593025 atol = 1.0e-14
    @test FINE_STRUCTURE_CONSTANT ≈ 0.0072973525643 atol = 1.0e-15
    @test KEV_TO_MEV == 1.0e-3
    @test SQRT_KEV_TO_SQRT_MEV ≈ sqrt(1.0e-3)
    @test FM2_TO_BARN == 0.01
    @test BARN_TO_FM2 == 100.0
    @test FM2_TO_MILLIBARN == 10.0
    @test MILLIBARN_TO_FM2 == 0.1
    @test AMPLITUDE_FORM == "lane-thomas-coherent"
    @test CG_PHASE_CONVENTION == "condon-shortley"
end

@testset "Quantum bookkeeping" begin
    @test coupled_twice_j(1, 0) == [1]
    @test coupled_twice_j(1, 1) == [0, 2]
    @test coupled_twice_j(2, 1) == [1, 3]
    @test_throws ArgumentError coupled_twice_j(-1, 1)
    @test_throws TypeError coupled_twice_j(true, 1)

    @test channel_parity(POSITIVE, POSITIVE, 0) === POSITIVE
    @test channel_parity(POSITIVE, POSITIVE, 1) === NEGATIVE
    @test channel_parity(NEGATIVE, POSITIVE, 1) === POSITIVE
    @test_throws ArgumentError channel_parity(POSITIVE, POSITIVE, -1)

    j3m = parse_jpi("3/2-")
    @test j3m == SpinParity(3, NEGATIVE)
    @test format_jpi(j3m) == "3/2-"
    @test parse_jpi("0+") == SpinParity(0, POSITIVE)
    @test format_jpi(SpinParity(0, POSITIVE)) == "0+"
    @test_throws ArgumentError parse_jpi("")
    @test_throws ArgumentError parse_jpi("3/2")
    @test_throws ArgumentError parse_jpi("3/4+")

    @test is_allowed_channel(1, 0, POSITIVE, POSITIVE, 1, 1, SpinParity(3, NEGATIVE))
    @test !is_allowed_channel(1, 0, POSITIVE, POSITIVE, 1, 0, SpinParity(3, NEGATIVE))
    @test !is_allowed_channel(1, 0, POSITIVE, POSITIVE, 1, 1, SpinParity(3, POSITIVE))
end

@testset "Channel kinematics" begin
    p = ParticleSpec("p", 1, 938.272, 1, POSITIVE)
    c12 = ParticleSpec("12C", 6, 11177.9, 0, POSITIVE)
    pair = ParticlePairSpec(p, c12, 0.0)
    @test reduced_mass_mev_c2(pair) ≈ 938.272 * 11177.9 / (938.272 + 11177.9)

    cls = classify_channel_energies(pair, [-0.5, 0.0, 0.5])
    @test cls.closed == BitVector([true, false, false])
    @test cls.threshold == BitVector([false, true, false])
    @test cls.open == BitVector([false, false, true])

    op = open_channel_coordinates(pair, [0.5, 1.5], [3.6, 4.0])
    @test size(op.rho) == (2, 2)
    @test all(>(0.0), op.eta)
    @test op.rho[1, 1] ≈ op.k_fm_inverse[1] * 3.6
    @test_throws ArgumentError open_channel_coordinates(pair, [0.0, 1.0], [3.6])
    @test_throws ArgumentError open_channel_coordinates(pair, [1.0], [0.0])

    cl = closed_channel_coordinates(pair, [-0.5], [3.6])
    @test cl.energy_gap_mev == [0.5]
    @test size(cl.kappa_a) == (1, 1)
    @test_throws ArgumentError closed_channel_coordinates(pair, [0.5], [3.6])

    @test_throws ArgumentError ParticleSpec("", 1, 938.0, 1, POSITIVE)
    @test_throws ArgumentError ParticleSpec("p", -1, 938.0, 1, POSITIVE)
    @test_throws ArgumentError ChannelSpec(pair, 1, 0, SpinParity(3, POSITIVE))
end

@testset "Types, Data, and Reaction JSON" begin
    p = Particle("p", 1, 938.272, "1/2+")
    c12 = Particle("12C", 6, 11177.9, "0+")
    pair = ChannelPair(p, c12)
    ch0 = ReactionChannel("p0", pair, 0, "1/2")
    ch1 = ReactionChannel("p1", pair, 1, "1/2")
    lvl = Level("3/2-", 3.5032, Dict("p1" => Gamma(60.0)))
    rxn = Reaction(3.6, 1.94351; channels = [ch0, ch1], levels = [lvl])

    @test entrance_pair(rxn) == pair
    @test reaction_pairs(rxn) == [pair]
    secs = reaction_sectors(rxn)
    @test length(secs) == 1
    @test secs[1].jpi == SpinParity(3, NEGATIVE)
    @test [c.label for c in secs[1].channels] == ["p1"]
    @test wigner_limit(rxn, "p1") > 0.0

    res = Resolution(; energy_sigma_mev = 0.01, angle_half_width_deg = 2.0)
    @test !is_correlated_kernel(res)
    pp = per_point(res, 3)
    @test pp.energy_sigma_mev == [0.01, 0.01, 0.01]
    @test pp.angle_half_width_deg == [2.0, 2.0, 2.0]
    @test_throws ArgumentError Resolution(; energy_sigma_mev = -0.1)
    @test_throws ArgumentError Resolution(; correlation = 0.5)

    ds = Dataset([0.5, 1.0], 90.0; values = [0.1, 0.2], sigma = [0.01, 0.02], resolution = res)
    @test n_points(ds) == 2
    @test has_values(ds)
    @test ds.theta_deg == [90.0, 90.0]
    @test Resonax.dataset_from_dict(Resonax.to_dict(ds)) == ds

    rxn_bg = with_background(rxn, [ds]; order = :linear)
    @test length(rxn_bg.backgrounds) == 3
    rxn_c = with_default_constraints(rxn_bg, [ds])
    @test rxn_c.levels[1].energy_range === nothing
    @test rxn_c.levels[1].width_max !== nothing
    @test rxn_c.backgrounds[1].min_width_mev ≈ 0.5
    @test Resonax.reaction_from_dict(Resonax.to_dict(rxn_c)) == rxn_c

    ds_in = Dataset([0.5, 1.8], 90.0; values = [0.1, 0.2], sigma = [0.01, 0.02], resolution = res)
    rxn_in = with_default_constraints(rxn_bg, [ds_in])
    @test rxn_in.levels[1].energy_range !== nothing
end
