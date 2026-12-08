# Setup-time Coulomb and Whittaker evaluation via Arblib.jl plus piecewise
# Chebyshev expansions in energy (zero Fortran, zero mpmath).

# --- Pure-Julia Chebyshev polynomial helpers --------------------------------

function _chebvander(x::AbstractVector{T}, degree::Int) where {T <: Number}
    n = length(x)
    V = Matrix{T}(undef, n, degree + 1)
    @inbounds for i in 1:n
        V[i, 1] = one(T)
    end
    if degree >= 1
        @inbounds for i in 1:n
            V[i, 2] = x[i]
        end
        for k in 2:degree
            @inbounds for i in 1:n
                V[i, k + 1] = 2 * x[i] * V[i, k] - V[i, k - 1]
            end
        end
    end
    return V
end

function _chebfit(x::AbstractVector{Float64}, y::AbstractMatrix{Float64}, degree::Int)
    V = _chebvander(x, degree)
    return V \ y
end

function _chebfit(x::AbstractVector{Float64}, y::AbstractVector{Float64}, degree::Int)
    V = _chebvander(x, degree)
    return vec(V \ reshape(y, :, 1))
end

# Clenshaw evaluation of sum_{k=0}^{d} c[k+1] T_k(x) for scalar or vector x.
function _chebval_scalar(x::T, coeffs::AbstractVector{Float64}) where {T <: Number}
    n = length(coeffs)
    n == 0 && return zero(T)
    n == 1 && return T(coeffs[1])
    b1 = zero(T)
    b2 = zero(T)
    two_x = 2 * x
    @inbounds for k in n:-1:2
        b0 = T(coeffs[k]) + two_x * b1 - b2
        b2 = b1
        b1 = b0
    end
    return @inbounds T(coeffs[1]) + x * b1 - b2
end

function _chebval(x::AbstractVector{T}, coeffs::AbstractVector{Float64}) where {T <: Number}
    return [_chebval_scalar(xi, coeffs) for xi in x]
end

function _chebval(x::AbstractVector{T}, coeffs::AbstractMatrix{Float64}) where {T <: Number}
    # coeffs has shape (degree + 1, n_col); returns (length(x), n_col).
    V = _chebvander(x, size(coeffs, 1) - 1)
    return V * coeffs
end

function _unwrap_phase(phases::AbstractVector{Float64})
    out = copy(phases)
    length(out) <= 1 && return out
    two_pi = 2.0 * pi
    @inbounds for i in 2:length(out)
        d = Float64(phases[i]) - Float64(phases[i - 1])
        # Wrap step difference into (-pi, pi], preserving +pi for positive wraps.
        d_mod = (-pi < d <= pi) ? d : begin
                w = mod(d + pi, two_pi) - pi
                (w == -pi && d > 0.0) ? pi : w
            end
        out[i] = out[i - 1] + d_mod
    end
    return out
end

function _unwrap_phase_cols!(arr::Array{Float64, 3}, q_idx::Int)
    # Unwrap quantity q_idx along axis 1 for every ell on axis 2.
    n_e, n_ell, _ = size(arr)
    for ell in 1:n_ell
        col = view(arr, :, ell, q_idx)
        arr[:, ell, q_idx] = _unwrap_phase(col)
    end
    return arr
end

# --- Arblib adaptive-precision Coulomb and Whittaker evaluation --------------

function _arb_ok(vals, target_bits::Int)
    for v in vals
        isfinite(v) || return false
        if !Arblib.iszero(v) && Arblib.rel_accuracy_bits(v) < target_bits
            return false
        end
    end
    return true
end

"""
    coulomb_functions_complex(z, eta, l; target_bits=64, max_prec=16384) -> (F, G, Fp, Gp)

Compute complex Coulomb wave functions `(F_l, G_l)` and radial derivatives
`(F_l', G_l')` using adaptive-precision Arb ball arithmetic.
"""
function coulomb_functions_complex(
        z::Complex, eta::Complex, l::Complex; target_bits::Int = 64, max_prec::Int = 16384
    )
    z_c = ComplexF64(z)
    eta_c = ComplexF64(eta)
    l_c = ComplexF64(l)

    prec = 128
    while prec <= max_prec
        F = AcbVector(2; prec = prec)
        G = AcbVector(2; prec = prec)
        Hp = AcbVector(2; prec = prec)
        Hn = AcbVector(2; prec = prec)
        Arblib.hypgeom_coulomb_jet!(
            F,
            G,
            Hp,
            Hn,
            Acb(l_c; prec = prec),
            Acb(eta_c; prec = prec),
            Acb(z_c; prec = prec),
            2,
            prec,
        )
        vals = (F[1], F[2], G[1], G[2])
        if _arb_ok(vals, target_bits)
            return ComplexF64(F[1]), ComplexF64(G[1]), ComplexF64(F[2]), ComplexF64(G[2])
        end
        prec *= 2
    end
    throw(DomainError((z_c, eta_c, l_c), "Arblib coulomb failed to converge within $(max_prec) bits"))
end

function coulomb_functions_complex(z::Number, eta::Number, l::Number; kwargs...)
    return coulomb_functions_complex(ComplexF64(z), ComplexF64(eta), ComplexF64(l); kwargs...)
end

function _coulomb_single_real(
        rho::Float64, eta::Float64, ell::Float64; target_bits::Int = 64, max_prec::Int = 16384
    )
    prec = 128
    while prec <= max_prec
        F = ArbVector(2; prec = prec)
        G = ArbVector(2; prec = prec)
        Arblib.hypgeom_coulomb_jet!(
            F,
            G,
            Arb(ell; prec = prec),
            Arb(eta; prec = prec),
            Arb(rho; prec = prec),
            2,
            prec,
        )
        vals = (F[1], F[2], G[1], G[2])
        if _arb_ok(vals, target_bits)
            return Float64(F[1]), Float64(G[1]), Float64(F[2]), Float64(G[2])
        end
        prec *= 2
    end
    throw(DomainError((rho, eta, ell), "Arblib coulomb failed to converge within $(max_prec) bits"))
end

"""
    coulomb_functions(rho, eta, ell_min=0.0, n_ell=1) -> (fc, gc, fcp, gcp)

Evaluate regular and irregular open-channel Coulomb functions `(F, G, F', G')`
for `n_ell` consecutive partial waves starting at `ell_min`.
"""
function coulomb_functions(
        rho::Real,
        eta::Real,
        ell_min::Real = 0.0,
        n_ell::Integer = 1;
        target_bits::Int = 64,
        max_prec::Int = 16384,
    )
    r = Float64(rho)
    et = Float64(eta)
    l0 = Float64(ell_min)
    nl = Int(n_ell)
    r > 0.0 || throw(ArgumentError("rho must be strictly positive"))
    nl >= 1 || throw(ArgumentError("n_ell must be positive"))

    fc = Vector{Float64}(undef, nl)
    gc = Vector{Float64}(undef, nl)
    fcp = Vector{Float64}(undef, nl)
    gcp = Vector{Float64}(undef, nl)
    for k in 1:nl
        f, g, fp, gp = _coulomb_single_real(
            r, et, l0 + (k - 1); target_bits = target_bits, max_prec = max_prec
        )
        fc[k] = f
        gc[k] = g
        fcp[k] = fp
        gcp[k] = gp
    end
    return fc, gc, fcp, gcp
end

"""
    whittaker_w_and_derivatives(z, kappa, mu; target_bits=64, max_prec=4096) -> (W, W', W'')

Evaluate the real Whittaker function `W_{kappa, mu}(z)` and its first two
derivatives for positive `z` using adaptive-precision Arb arithmetic.
"""
function whittaker_w_and_derivatives(
        z::Real, kappa::Real, mu::Real; target_bits::Int = 64, max_prec::Int = 4096
    )
    zv = Float64(z)
    kv = Float64(kappa)
    mv = Float64(mu)
    zv > 0.0 || throw(ArgumentError("z must be strictly positive"))

    prec = 128
    while prec <= max_prec
        za = Arb(zv; prec = prec)
        ka = Arb(kv; prec = prec)
        ma = Arb(mv; prec = prec)
        c = ma + Arb(0.5; prec = prec)
        a = c - ka
        b = 1 + 2 * ma

        u0 = Arb(; prec = prec)
        u1 = Arb(; prec = prec)
        u2 = Arb(; prec = prec)
        Arblib.hypgeom_u!(u0, a, b, za, prec)
        Arblib.hypgeom_u!(u1, a + 1, b + 1, za, prec)
        Arblib.hypgeom_u!(u2, a + 2, b + 2, za, prec)

        du = -a * u1
        d2u = a * (a + 1) * u2
        pref = exp(-za / 2) * (za^c)
        alpha = -Arb(0.5; prec = prec) + c / za
        dalpha = -c / (za * za)

        w0 = pref * u0
        w1 = pref * (alpha * u0 + du)
        w2 = pref * ((alpha * alpha + dalpha) * u0 + 2 * alpha * du + d2u)
        if _arb_ok((w0, w1, w2), target_bits)
            return Float64(w0), Float64(w1), Float64(w2)
        end
        prec *= 2
    end
    throw(DomainError((zv, kv, mv), "Arblib Whittaker failed to converge within $(max_prec) bits"))
end

"""
    closed_channel_shift_function(kappa_rho, eta, ell) -> Float64

Evaluate the closed-channel shift function `S_ell = kappa_rho * W'(kappa_rho) / W(kappa_rho)`
for positive `kappa_rho` and non-negative repulsive Sommerfeld parameter `eta`.
"""
function closed_channel_shift_function(
        kappa_rho::Real, eta::Real, ell::Integer; target_bits::Int = 64, max_prec::Int = 4096
    )
    kr = Float64(kappa_rho)
    et = Float64(eta)
    l = _validate_ell(ell)
    kr > 0.0 || throw(ArgumentError("kappa_rho must be strictly positive"))
    et >= 0.0 || throw(ArgumentError("eta must be non-negative (repulsive Coulomb only)"))

    prec = 128
    while prec <= max_prec
        ka = Arb(kr; prec = prec)
        eta_a = Arb(et; prec = prec)
        a = Arb(l + 1; prec = prec) + eta_a
        b = Arb(2 * l + 2; prec = prec)
        two_kr = 2 * ka

        u0 = Arb(; prec = prec)
        u1 = Arb(; prec = prec)
        Arblib.hypgeom_u!(u0, a, b, two_kr, prec)
        Arblib.hypgeom_u!(u1, a + 1, b + 1, two_kr, prec)

        s = -ka + (l + 1) - two_kr * a * (u1 / u0)
        if _arb_ok((s,), target_bits)
            return Float64(s)
        end
        prec *= 2
    end
    throw(DomainError((kr, et, l), "Arblib closed shift failed to converge within $(max_prec) bits"))
end

"""
    neutral_coulomb_l(reduced_mass_mev, radius_fm, threshold_mev, ell, z) -> ComplexF64

Exact neutral-pair `L_ell(z) = S_ell + i P_ell` via spherical Hankel recurrence.
"""
function neutral_coulomb_l(
        reduced_mass_mev::Float64,
        radius_fm::Float64,
        threshold_mev::Float64,
        ell::Int,
        z::ComplexF64,
    )
    own = z - threshold_mev
    if real(own) >= 0.0
        rho = sqrt(2.0 * reduced_mass_mev * own) * radius_fm / HBAR_C_MEV_FM
        l_val = im * rho
        for j in 1:ell
            l_val = (rho * rho) / (j - l_val) - j
        end
        return ComplexF64(l_val)
    else
        rho_c = sqrt(2.0 * reduced_mass_mev * (-own)) * radius_fm / HBAR_C_MEV_FM
        s_val = -rho_c
        for j in 1:ell
            s_val = -(rho_c * rho_c) / (j - s_val) - j
        end
        return ComplexF64(s_val)
    end
end

# --- Coulomb grid -----------------------------------------------------------

"""
    CoulombGrid

Tabulated `(P_ell, S_ell, cos phi_ell, sin phi_ell)` and raw `(F, G, F', G')`
over a Cartesian `(rho, eta)` grid, each shaped `(n_rho, n_eta, n_ell)`.
"""
struct CoulombGrid
    rho::Vector{Float64}
    eta::Vector{Float64}
    ell_min::Int
    fc::Array{Float64, 3}
    gc::Array{Float64, 3}
    fcp::Array{Float64, 3}
    gcp::Array{Float64, 3}
    p::Array{Float64, 3}
    s::Array{Float64, 3}
    cos_phi::Array{Float64, 3}
    sin_phi::Array{Float64, 3}
end

"""
    generate_coulomb_grid(rho, eta; ell_min=0, n_ell=1) -> CoulombGrid

Tabulate `P_ell`, `S_ell`, and `cos/sin phi_ell` on the Cartesian product of
`rho` and `eta` for `n_ell` consecutive partial waves starting at `ell_min`.
"""
function generate_coulomb_grid(
        rho::AbstractVector{<:Real},
        eta::AbstractVector{<:Real};
        ell_min::Integer = 0,
        n_ell::Integer = 1,
    )
    rho_v = Float64.(collect(rho))
    eta_v = Float64.(collect(eta))
    l0 = _validate_ell(ell_min)
    nl = Int(n_ell)
    nl >= 1 || throw(ArgumentError("n_ell must be positive"))
    any(r -> r <= 0.0, rho_v) && throw(ArgumentError("rho must be strictly positive (open-channel branch)"))

    nr, ne = length(rho_v), length(eta_v)
    fc = Array{Float64, 3}(undef, nr, ne, nl)
    gc = Array{Float64, 3}(undef, nr, ne, nl)
    fcp = Array{Float64, 3}(undef, nr, ne, nl)
    gcp = Array{Float64, 3}(undef, nr, ne, nl)

    for (i, ri) in enumerate(rho_v), (j, ej) in enumerate(eta_v)
        f, g, fp, gp = coulomb_functions(ri, ej, l0, nl)
        fc[i, j, :] = f
        gc[i, j, :] = g
        fcp[i, j, :] = fp
        gcp[i, j, :] = gp
    end

    denom = fc .^ 2 .+ gc .^ 2
    rho_3d = reshape(rho_v, nr, 1, 1)
    p = rho_3d ./ denom
    s = rho_3d .* (fc .* fcp .+ gc .* gcp) ./ denom
    amp = sqrt.(denom)
    cos_phi = gc ./ amp
    sin_phi = fc ./ amp

    return CoulombGrid(rho_v, eta_v, l0, fc, gc, fcp, gcp, p, s, cos_phi, sin_phi)
end

# --- Piecewise Chebyshev expansions in signed root energy -------------------

"""Chebyshev polynomial degrees tried per piece in order."""
const DEGREES = (8, 16, 32)

"""Default held-out tolerance for Chebyshev Coulomb expansions."""
const DEFAULT_TOLERANCE = 1.0e-10

"""Default half width of the threshold gap in MeV."""
const DEFAULT_THRESHOLD_GAP_MEV = 1.0e-3

"""Maximum `2 * pi * eta` on the open side of a charged pair."""
const MAX_COULOMB_EXPONENT = 100.0

const _MAX_PIECES = 512
const _N_QUANTITIES = 3
const _ROOT_FLOOR_MEV = 1.0e-30

"""
    CoulombExpansion

Piecewise Chebyshev expansion of `(log P_ell, S_ell, phi_ell)` in signed root
energy `t = sign(E) * sqrt(|E|)`. `coefficients` has shape
`(degree + 1, 3, n_ell, n_piece)`.
"""
struct CoulombExpansion
    lower::Vector{Float64}
    upper::Vector{Float64}
    is_open::Vector{Float64}
    coefficients::Array{Float64, 4}
end

"""
    coulomb_values(charge_product, reduced_mass_mev, radius_fm, energies_mev, n_ell) -> Array{Float64, 3}

Compute `(log P_ell, S_ell, phi_ell)` with shape `(n_energy, n_ell, 3)` at
energies measured from the pair threshold. All energies must stay on one side.
"""
function coulomb_values(
        charge_product::Integer,
        reduced_mass_mev::Real,
        radius_fm::Real,
        energies_mev::AbstractVector{<:Real},
        n_ell::Integer,
    )
    energies = Float64.(collect(energies_mev))
    nl = Int(n_ell)
    zp = Int(charge_product)
    mu = Float64(reduced_mass_mev)
    rad = Float64(radius_fm)
    values = zeros(Float64, length(energies), nl, _N_QUANTITIES)
    isempty(energies) && return values

    is_open = energies[1] > 0.0
    if any(e -> (e > 0.0) != is_open || e == 0.0, energies)
        throw(ArgumentError("all energies must be on one side of the threshold"))
    end

    scale = FINE_STRUCTURE_CONSTANT * zp * mu
    for (i, energy) in enumerate(energies)
        k = sqrt(2.0 * mu * abs(energy)) / HBAR_C_MEV_FM
        eta = scale / (HBAR_C_MEV_FM * k)
        rho = k * rad
        if !is_open
            for ell in 0:(nl - 1)
                values[i, ell + 1, 2] = closed_channel_shift_function(rho, eta, ell)
            end
            continue
        end
        f, g, fp, gp = coulomb_functions(rho, eta, 0.0, nl)
        denom = f .^ 2 .+ g .^ 2
        values[i, :, 1] = log.(rho ./ denom)
        values[i, :, 2] = rho .* (f .* fp .+ g .* gp) ./ denom
        values[i, :, 3] = atan.(f, g)
    end
    if !all(isfinite, values)
        throw(
            ArgumentError(
                "Coulomb functions are not finite in [$(minimum(energies)), $(maximum(energies))] MeV"
            )
        )
    end
    return values
end

function _lobatto(n::Int)
    return reverse([cos(pi * j / n) for j in 0:n])
end

function _cheb_error(fitted::Array{Float64, 3}, reference::Array{Float64, 3})
    err = abs.(fitted .- reference)
    err[:, :, 2] ./= max.(1.0, abs.(reference[:, :, 2]))
    return maximum(err)
end

function _fit_piece(table::Function, lower::Float64, upper::Float64, tolerance::Float64)
    finest = 2 * DEGREES[end]
    x_all = _lobatto(finest)
    cache = Dict{Int, Array{Float64, 2}}()

    function values_at(indices::Vector{Int})
        missing = [j for j in indices if !haskey(cache, j)]
        if !isempty(missing)
            t = 0.5 .* (lower + upper) .+ 0.5 .* (upper - lower) .* x_all[missing]
            computed = table(t)
            for (row_idx, j) in enumerate(missing)
                cache[j] = computed[row_idx, :, :]
            end
        end
        n_ell = size(cache[indices[1]], 1)
        out = Array{Float64, 3}(undef, length(indices), n_ell, _N_QUANTITIES)
        for (i, j) in enumerate(indices)
            out[i, :, :] = cache[j]
        end
        return out
    end

    for degree in DEGREES
        stride = finest ÷ (2 * degree)
        indices = collect(1:stride:(finest + 1))
        vals = values_at(indices)
        _unwrap_phase_cols!(vals, 3)

        fit_vals = vals[1:2:end, :, :]
        held_vals = vals[2:2:end, :, :]
        x_fit = x_all[indices[1:2:end]]
        x_held = x_all[indices[2:2:end]]
        n_ell = size(vals, 2)

        y_mat = reshape(fit_vals, degree + 1, n_ell * _N_QUANTITIES)
        coeffs_2d = _chebfit(x_fit, y_mat, degree) # (degree + 1, n_ell * 3)
        fitted_2d = _chebval(x_held, coeffs_2d)
        fitted = reshape(fitted_2d, size(held_vals))
        if _cheb_error(fitted, held_vals) <= tolerance
            # Return shape (degree + 1, 3, n_ell)
            raw = reshape(coeffs_2d, degree + 1, n_ell, _N_QUANTITIES)
            return permutedims(raw, (1, 3, 2))
        end
    end
    return nothing
end

function _cover!(
        table::Function,
        lower::Float64,
        upper::Float64,
        tolerance::Float64,
        pieces::Vector{Tuple{Float64, Float64, Array{Float64, 3}}},
    )
    stack = Tuple{Float64, Float64}[(lower, upper)]
    while !isempty(stack)
        a, b = pop!(stack)
        coeffs = _fit_piece(table, a, b, tolerance)
        if coeffs !== nothing
            push!(pieces, (a, b, coeffs))
            continue
        end
        if length(pieces) + length(stack) >= _MAX_PIECES
            throw(
                ArgumentError(
                    "Coulomb functions could not be expanded to $(tolerance) on t in [$(lower), $(upper)] MeV^(1/2) within $(_MAX_PIECES) pieces"
                )
            )
        end
        mid = 0.5 * (a + b)
        push!(stack, (mid, b))
        push!(stack, (a, mid))
    end
    return pieces
end

function _charged_threshold_bridge(
        charge_product::Int,
        reduced_mass_mev::Float64,
        radius_fm::Float64,
        gap::Float64,
        open_start::Float64,
        n_ell::Int,
        tolerance::Float64,
    )
    d = open_start
    neg_factors = [-2.5, -2.0, -1.6, -1.3, -1.0] .* d
    neg_e = gap < 0.9 * d ? sort!(vcat(neg_factors, -gap)) : neg_factors
    pos_e = [1.0, 1.25, 1.5, 1.8, 2.1, 2.5] .* d

    neg_s = coulomb_values(charge_product, reduced_mass_mev, radius_fm, neg_e, n_ell)[:, :, 2]
    pos_s = coulomb_values(charge_product, reduced_mass_mev, radius_fm, pos_e, n_ell)[:, :, 2]
    all_e = vcat(neg_e, pos_e)
    all_s = vcat(neg_s, pos_s)
    poly = _chebfit(all_e ./ (2.5 * d), all_s, length(all_e) - 1)

    function bridge_table(e::AbstractVector{Float64})
        out = zeros(Float64, length(e), n_ell, _N_QUANTITIES)
        out[:, :, 2] = _chebval(e ./ (2.5 * d), poly)
        return out
    end

    coeffs = _fit_piece(bridge_table, -gap, open_start, tolerance)
    if coeffs === nothing
        throw(
            ArgumentError(
                "closed-channel shift bridge could not be fitted on [-$(gap), $(open_start)] MeV to $(tolerance)"
            )
        )
    end
    return coeffs
end

"""
    build_coulomb_expansion(charge_product, reduced_mass_mev, radius_fm, energy_range_mev, n_ell; tolerance=DEFAULT_TOLERANCE, threshold_gap_mev=DEFAULT_THRESHOLD_GAP_MEV) -> CoulombExpansion

Build a piecewise Chebyshev expansion of `(log P_ell, S_ell, phi_ell)` in signed
root energy over `energy_range_mev` (relative to the pair threshold).
"""
function build_coulomb_expansion(
        charge_product::Integer,
        reduced_mass_mev::Real,
        radius_fm::Real,
        energy_range_mev::Tuple{Real, Real},
        n_ell::Integer;
        tolerance::Real = DEFAULT_TOLERANCE,
        threshold_gap_mev::Real = DEFAULT_THRESHOLD_GAP_MEV,
    )
    zp = Int(charge_product)
    mu = Float64(reduced_mass_mev)
    rad = Float64(radius_fm)
    lo, hi = Float64(energy_range_mev[1]), Float64(energy_range_mev[2])
    nl = Int(n_ell)
    tol = Float64(tolerance)
    gap = Float64(threshold_gap_mev)

    lo < hi || throw(ArgumentError("energy_range_mev must be increasing, got $(energy_range_mev)"))
    gap > 0.0 || throw(ArgumentError("threshold_gap_mev must be positive"))
    zp >= 0 || throw(ArgumentError("only repulsive Coulomb (charge_product >= 0) is supported"))

    open_table(t) = coulomb_values(zp, mu, rad, t .^ 2, nl)
    closed_table(t) = coulomb_values(zp, mu, rad, -(t .^ 2), nl)

    closed = Tuple{Float64, Float64, Array{Float64, 3}}[]
    opened = Tuple{Float64, Float64, Array{Float64, 3}}[]

    if lo < -gap
        mirrored = Tuple{Float64, Float64, Array{Float64, 3}}[]
        _cover!(closed_table, sqrt(max(-hi, gap)), sqrt(-lo), tol, mirrored)
        for (a, b, coeffs) in reverse(mirrored)
            deg_p1 = size(coeffs, 1)
            sign_vec = [iseven(k - 1) ? 1.0 : -1.0 for k in 1:deg_p1]
            push!(closed, (-b, -a, coeffs .* sign_vec))
        end
    end

    eta_max = MAX_COULOMB_EXPONENT / (2.0 * pi)
    coulomb_floor = mu * (FINE_STRUCTURE_CONSTANT * zp / eta_max)^2 / 2.0
    open_start = max(gap, coulomb_floor)

    bridge = Tuple{Float64, Float64, Array{Float64, 3}}[]
    if zp > 0 && lo < open_start && hi > -gap
        b_coeffs = _charged_threshold_bridge(zp, mu, rad, gap, open_start, nl, tol)
        push!(bridge, (-sqrt(gap), sqrt(open_start), b_coeffs))
    end

    if hi > open_start || isempty(closed)
        start = max(lo, open_start)
        ending = hi > start ? hi : 2.0 * start
        _cover!(open_table, sqrt(start), sqrt(ending), tol, opened)
    end

    pieces = vcat(closed, bridge, opened)
    max_deg_p1 = maximum(size(c, 1) for (_, _, c) in pieces)
    n_piece = length(pieces)
    coeffs_out = zeros(Float64, max_deg_p1, _N_QUANTITIES, nl, n_piece)
    lower_out = Vector{Float64}(undef, n_piece)
    upper_out = Vector{Float64}(undef, n_piece)
    is_open_out = Vector{Float64}(undef, n_piece)

    n_closed_plus_bridge = length(closed) + length(bridge)
    for (i, (a, b, c)) in enumerate(pieces)
        lower_out[i] = a
        upper_out[i] = b
        is_open_out[i] = i > n_closed_plus_bridge ? 1.0 : 0.0
        coeffs_out[1:size(c, 1), :, :, i] = c
    end

    return CoulombExpansion(lower_out, upper_out, is_open_out, coeffs_out)
end

function _evaluate_coulomb_point(
        lower::Vector{Float64},
        upper::Vector{Float64},
        is_open::Vector{Float64},
        coefficients::Array{Float64, 4},
        e::T,
    ) where {T <: Real}
    n_piece = length(lower)
    n_ell = size(coefficients, 3)

    e_val = Float64(e) # piece selection uses primal value
    root_sel = e_val >= 0.0 ? sqrt(max(e_val, _ROOT_FLOOR_MEV)) : -sqrt(max(-e_val, _ROOT_FLOOR_MEV))
    k = clamp(searchsortedlast(lower, root_sel), 1, n_piece)
    lo = lower[k]
    hi = upper[k]
    is_bridge = lo < 0.0 && hi > 0.0

    x = if is_bridge
        e_lo = -lo * lo
        e_hi = hi * hi
        e_clipped = clamp(e, T(e_lo), T(e_hi))
        (2 * e_clipped - T(e_lo + e_hi)) / T(e_hi - e_lo)
    else
        root_e = e >= zero(T) ? sqrt(max(e, T(_ROOT_FLOOR_MEV))) : -sqrt(max(-e, T(_ROOT_FLOOR_MEV)))
        root_clipped = clamp(root_e, T(lo), T(hi))
        (2 * root_clipped - T(lo + hi)) / T(hi - lo)
    end

    open_flag = is_open[k]
    p = Vector{T}(undef, n_ell)
    s = Vector{T}(undef, n_ell)
    cphi = Vector{T}(undef, n_ell)
    sphi = Vector{T}(undef, n_ell)

    @inbounds for ell in 1:n_ell
        log_p = _chebval_scalar(x, view(coefficients, :, 1, ell, k))
        s_val = _chebval_scalar(x, view(coefficients, :, 2, ell, k))
        phi_raw = _chebval_scalar(x, view(coefficients, :, 3, ell, k))
        phi = open_flag == 0.0 ? zero(T) : phi_raw
        p[ell] = open_flag * exp(log_p)
        s[ell] = s_val
        cphi[ell] = cos(phi)
        sphi[ell] = sin(phi)
    end
    return p, s, cphi, sphi
end

"""
    evaluate_coulomb_expansion(exp::CoulombExpansion, energy_mev) -> (P, S, cos_phi, sin_phi)

Evaluate `(P_ell, S_ell, cos phi_ell, sin phi_ell)` at scalar or array
centre-of-mass energy `energy_mev` (relative to the pair threshold).
"""
function evaluate_coulomb_expansion(exp::CoulombExpansion, energy_mev::Real)
    return _evaluate_coulomb_point(exp.lower, exp.upper, exp.is_open, exp.coefficients, energy_mev)
end

function evaluate_coulomb_expansion(exp::CoulombExpansion, energies_mev::AbstractArray{T}) where {T <: Real}
    n_ell = size(exp.coefficients, 3)
    sz = size(energies_mev)
    p = Array{T}(undef, n_ell, sz...)
    s = Array{T}(undef, n_ell, sz...)
    cphi = Array{T}(undef, n_ell, sz...)
    sphi = Array{T}(undef, n_ell, sz...)

    lin = LinearIndices(energies_mev)
    @inbounds for idx in eachindex(energies_mev)
        pv, sv, cv, svp = _evaluate_coulomb_point(
            exp.lower, exp.upper, exp.is_open, exp.coefficients, energies_mev[idx]
        )
        j = lin[idx]
        for ell in 1:n_ell
            p[ell, j] = pv[ell]
            s[ell, j] = sv[ell]
            cphi[ell, j] = cv[ell]
            sphi[ell, j] = svp[ell]
        end
    end
    return p, s, cphi, sphi
end

"""
    coulomb_relative_phase(eta, ell::Integer) -> Number

Relative Coulomb phase shift `omega_ell(eta) = sum_{s=1}^ell atan(eta / s)`.
"""
function coulomb_relative_phase(eta::T, ell::Integer) where {T <: Number}
    l = _validate_ell(ell)
    l == 0 && return zero(eta)
    acc = zero(float(eta))
    for s in 1:l
        acc += atan(eta / s)
    end
    return acc
end
