using JSON
using LinearAlgebra
using Random
using Resonax
using Test

isdefined(@__MODULE__, :_optimizer_case) || function _optimizer_case(case::AbstractString)
    dir = joinpath(@__DIR__, "fixtures", "optimizer", case)
    info = JSON.parsefile(joinpath(dir, "problem.json"))
    rxn = Resonax.reaction_from_file(joinpath(dir, "start_reaction.json"); zero_based = true)
    files = sort(filter(f -> startswith(f, "dataset_"), readdir(dir)); by = f -> parse(Int, f[9:(end - 5)]))
    datasets = [Resonax.dataset_from_file(joinpath(dir, f); zero_based = true) for f in files]
    return rxn, datasets, info
end

# A random symmetric matrix with the eigenvalues `λ`.
function _sym_with_eigs(rng, λ)
    Q = Matrix(qr(randn(rng, length(λ), length(λ))).Q)
    return Symmetric(Q * Diagonal(λ) * transpose(Q))
end

@testset "Local solver" begin
    rng = Random.MersenneTwister(11)

    @testset "Saddle-free trust-region step" begin
        H = _sym_with_eigs(rng, [-3.0, 0.5, 2.0, 40.0])
        g = randn(rng, 4)
        m = Resonax._TRModel(Matrix(H))
        @test m.λ_min ≈ -3.0
        absH = m.Q * Diagonal(m.d) * transpose(m.Q)
        newton = -(absH \ g)
        # Inside the radius the step is the saddle-free Newton step.
        p = Resonax._exact_step!(m, g, 10 * norm(newton))
        @test m.μ == 0
        @test isapprox(p, newton; rtol = 1.0e-12)
        @test Resonax._expected_gain(m, g) ≈ -dot(g, newton) / 2
        # On the boundary: ‖p‖ = Δ to the solver tolerance 1e-6, and p solves the
        # shifted system.
        Δ = 0.3 * norm(newton)
        p = Resonax._exact_step!(m, g, Δ)
        @test m.μ > 0
        @test isapprox(norm(p), Δ; rtol = 1.0e-6)
        @test isapprox((absH + m.μ * I) * p, -g; rtol = 1.0e-10)
        @test dot(g, p) < 0
        @test Resonax._curvature(m, p) ≈ dot(p, absH * p)
        # The empty walk set.
        m0 = Resonax._TRModel(zeros(0, 0))
        @test Resonax._expected_gain(m0, Float64[]) == 0
    end

    @testset "Dogleg step of the BFGS model" begin
        H = _sym_with_eigs(rng, [0.2, 1.0, 5.0])
        m = Resonax._TRModel(Matrix(H))
        Resonax._start_bfgs!(m)
        @test !m.exact
        @test isapprox(m.B * m.W, I; atol = 1.0e-12)
        g = randn(rng, 3)
        p_n = -(m.W * g)
        @test Resonax._dogleg_step(m, g, 2 * norm(p_n)) ≈ p_n
        for Δ in (0.5 * norm(p_n), 1.0e-3 * norm(p_n))
            p = Resonax._dogleg_step(m, g, Δ)
            @test isapprox(norm(p), Δ; rtol = 1.0e-12)
            @test dot(g, p) < 0
        end
    end

    @testset "Damped BFGS update" begin
        H = _sym_with_eigs(rng, [0.5, 1.0, 3.0, 9.0])
        m = Resonax._TRModel(Matrix(H))
        s = randn(rng, 4)
        # Curvature in the range of the model: the plain BFGS update. The secant
        # conditions B s = y and W y = s hold to rounding.
        y = 1.3 .* (m.Q * (m.d .* (transpose(m.Q) * s)))
        @test Resonax._bfgs_update!(m, s, y)
        @test isapprox(m.B * s, y; rtol = 1.0e-10)
        @test isapprox(m.W * y, s; rtol = 1.0e-10)
        @test isapprox(m.B * m.W, I; atol = 1.0e-9)
        @test issymmetric(m.B) && issymmetric(m.W)
        # Negative curvature: Powell damping keeps the model positive definite.
        s2 = randn(rng, 4)
        @test Resonax._bfgs_update!(m, s2, -s2)
        @test isposdef(Symmetric(m.B)) && isposdef(Symmetric(m.W))
        # Curvature far above the model (ratio > 5): skip the update.
        B_before = copy(m.B)
        s3 = randn(rng, 4)
        @test !Resonax._bfgs_update!(m, s3, 100.0 .* (m.B * s3))
        @test m.B == B_before
    end

    @testset "Active set" begin
        lo = [0.0, -1.0, -Inf, 2.0]
        hi = [1.0, 1.0, Inf, 2.0]
        u = [0.0, 1.0, 0.5, 2.0]
        g = [1.0, 1.0, -3.0, 0.0]
        # At the lower bound with g > 0 and at a fixed parameter: held. At the upper
        # bound with g > 0: free to move down.
        held = Resonax._outward(u, g, lo, hi)
        @test held == BitVector([true, false, false, true])
        @test Resonax._inward(held, u, [-1.0, 1.0, 0.0, 5.0], lo, hi) == BitVector([true, false, false, false])
        t, hit = Resonax._box_step([0.5, 0.0], [1.0, -4.0], [0.0, -1.0], [1.0, 1.0])
        @test t ≈ 0.25
        @test hit == [false, true]
        t, hit = Resonax._box_step([0.5, 0.0], [0.1, 0.1], [0.0, -1.0], [1.0, 1.0])
        @test t == 1 && !any(hit)
        # The Schur downdate of W is the inverse of the reduced B.
        H = _sym_with_eigs(rng, [0.3, 1.0, 2.0, 7.0, 11.0])
        B = Matrix(H)
        W = inv(B)
        keep = [true, false, true, true, false]
        B2, W2 = Resonax._remove_from_model(B, W, keep)
        @test B2 == B[keep, keep]
        @test isapprox(W2, inv(B2); rtol = 1.0e-10)
        # A parameter that joins the walk set starts uncoupled with curvature d.
        d = [4.0, 5.0, 6.0, 7.0, 8.0]
        B3, W3 = Resonax._add_to_model(B2, W2, [1, 3, 4], [1, 2, 3, 4], d)
        @test B3[2, 2] == 5.0 && W3[2, 2] == 1 / 5.0
        @test B3[[1, 3, 4], [1, 3, 4]] == B2
        @test all(iszero, B3[2, [1, 3, 4]])
    end

    # The Gate 3 minima of the prototype (jaxrmat `fixtures/optimizer_second_order/
    # cpu.json`, `fast` cases): the final objective (chi-squared plus the penalties at
    # the final weights) and chi-squared.
    references = Dict(
        "c12_obs" => (objective = 3003.234069297768, chi2 = 3002.715487716987),
        "a4_4lvl" => (objective = 295.4515575390547, chi2 = 295.4515575390547),
        "n14_obs" => (objective = 167.20667599720227, chi2 = 167.2063501130678),
    )
    @testset "Gate 3 minima: $(case)" for case in ("c12_obs", "a4_4lvl", "n14_obs")
        rxn, datasets, _ = _optimizer_case(case)
        p = Problem(rxn, datasets)
        r = fit(p)
        ref = references[case]
        @test r.converged
        @test r.fold_ok
        @test r.iterations < 150
        # The stop rule ends the fit when the model expects less than
        # tol = chi2_tol max(1, chi2 / dof) of further decrease. The end point is
        # therefore within tol of the minimum objective (measured: within 0.01). A
        # lower objective than the reference is allowed.
        tol = 0.01 * max(1, r.chi2 / r.dof)
        @test r.objective <= ref.objective + tol
        @test r.objective >= ref.objective - tol
        # Chi-squared can trade against the penalties by about tol.
        @test isapprox(r.chi2, ref.chi2; atol = 2 * tol)
        @test isapprox(r.chi2, chi2(p, r.x); rtol = 1.0e-12)
        @test reduced_chi2(r) ≈ r.chi2 / r.dof
        @test occursin("FitResult", repr(MIME"text/plain"(), r))
    end

    @testset "Bounds" begin
        rxn, datasets, _ = _optimizer_case("n14_obs")
        p = Problem(rxn, datasets)
        free = fit(p)
        # Put an upper bound below the minimum of one level energy: the fit ends at
        # that bound, and the gradient pushes out of the box there.
        i = findfirst(n -> contains(n, "energy"), p.names)
        p.upper[i] = free.x[i] - 2 * p.scale[i]
        r = fit(p)
        @test r.converged
        @test r.x[i] == p.upper[i]
        @test p.names[i] in r.at_bound
        bw, sw = Resonax._stage_schedule(p)[end]
        g = Resonax._sector_derivatives(p, r.x; brune_weight = bw, smoothness_weight = sw, hessian = false).gradient
        @test g[i] < 0
        @test all(p.lower .<= r.x .<= p.upper)
        # A start outside the bounds is moved onto them.
        x0 = copy(p.x0)
        x0[i] = p.upper[i] + 10 * p.scale[i]
        @test fit(p; x0 = x0).x[i] <= p.upper[i]
    end

    @testset "Argument checks and invalid start" begin
        rxn, datasets, _ = _optimizer_case("n14_obs")
        p = Problem(rxn, datasets)
        @test_throws ArgumentError fit(p; x0 = p.x0[1:2])
        @test_throws ArgumentError fit(p; chi2_tol = 0.0)
        # Large amplitudes in the two-level 3/2+ sector make Brune's N indefinite.
        x = copy(p.x0)
        for (k, name) in enumerate(p.names)
            startswith(name, "3/2+") && contains(name, "width") && (x[k] *= 40.0)
        end
        r = fit(p; x0 = x)
        @test !r.converged
        @test contains(r.message, "outside the valid domain")
        # A fit with no iterations left ends at once.
        r = fit(p; max_iterations = 0)
        @test !r.converged
        @test r.iterations == 0
        @test r.message == "iteration limit reached"
    end
end
