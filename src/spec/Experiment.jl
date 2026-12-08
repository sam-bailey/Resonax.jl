# Setup-time quadrature for the experimental forward operator:
# - angular acceptance windows,
# - 1-D Gaussian energy convolution,
# - correlated 2-D (E_x, theta_cm) resolution kernels and TTIK kinematics.

# --- Pure-Julia Golub-Welsch Gauss quadrature -------------------------------

"""
    gauss_legendre(n::Integer) -> (nodes::Vector{Float64}, weights::Vector{Float64})

Compute `n`-point Gauss-Legendre quadrature nodes and weights on `[-1, 1]`.
"""
function gauss_legendre(n::Integer)
    m = Int(n)
    m >= 1 || throw(ArgumentError("n must be positive"))
    if m == 1
        return [0.0], [2.0]
    end
    off = [k / sqrt(4.0 * k * k - 1.0) for k in 1:(m - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, m), off))
    nodes = 0.5 .* (F.values .- reverse(F.values))
    w_raw = 2.0 .* (vec(F.vectors[1, :]) .^ 2)
    weights = 0.5 .* (w_raw .+ reverse(w_raw))
    return nodes, weights
end

"""
    gauss_hermite_prob(n::Integer) -> (nodes::Vector{Float64}, weights::Vector{Float64})

Compute `n`-point probabilists' Gauss-Hermite quadrature nodes and normalized
weights (`sum(weights) == 1.0`) for weight `exp(-x^2 / 2) / sqrt(2 * pi)`.
"""
function gauss_hermite_prob(n::Integer)
    m = Int(n)
    m >= 1 || throw(ArgumentError("n must be positive"))
    if m == 1
        return [0.0], [1.0]
    end
    off = [sqrt(Float64(k)) for k in 1:(m - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, m), off))
    nodes = 0.5 .* (F.values .- reverse(F.values))
    w_raw = vec(F.vectors[1, :]) .^ 2
    weights = 0.5 .* (w_raw .+ reverse(w_raw))
    weights ./= sum(weights)
    return nodes, weights
end

# --- Resolution helpers -----------------------------------------------------

"""
    AngularAcceptance

Half width in degrees of a detector acceptance window in centre-of-mass angle.
"""
struct AngularAcceptance
    half_width_deg::Union{Float64, Vector{Float64}}
end

Base.:(==)(a::AngularAcceptance, b::AngularAcceptance) = a.half_width_deg == b.half_width_deg

"""
    angular_acceptance(half_width_deg) -> AngularAcceptance

Construct an acceptance window from a non-negative scalar or 1-D vector.
"""
function angular_acceptance(half_width_deg::Real)
    w = Float64(half_width_deg)
    w >= 0.0 || throw(ArgumentError("half_width_deg must be non-negative"))
    return AngularAcceptance(w)
end

function angular_acceptance(half_width_deg::AbstractArray)
    ndims(half_width_deg) <= 1 || throw(ArgumentError("half_width_deg must be a scalar or 1-D array"))
    if ndims(half_width_deg) == 0
        return angular_acceptance(half_width_deg[])
    end
    w = Float64.(collect(half_width_deg))
    any(x -> x < 0.0, w) && throw(ArgumentError("half_width_deg must be non-negative"))
    return AngularAcceptance(w)
end

function _broadcast_pair(a, b)
    va = a isa Real ? [Float64(a)] : Float64.(collect(a))
    vb = b isa Real ? [Float64(b)] : Float64.(collect(b))
    n = max(length(va), length(vb))
    (length(va) == 1 || length(va) == n) || throw(ArgumentError("array lengths do not broadcast"))
    (length(vb) == 1 || length(vb) == n) || throw(ArgumentError("array lengths do not broadcast"))
    return (length(va) == 1 ? fill(va[1], n) : va), (length(vb) == 1 ? fill(vb[1], n) : vb)
end

"""
    check_acceptance_window(theta_deg, half_width_deg)

Throw `ArgumentError` if any nonzero acceptance window leaves `(0, 180]` degrees.
"""
function check_acceptance_window(theta_deg, half_width_deg)
    th, wd = _broadcast_pair(theta_deg, half_width_deg)
    for i in eachindex(th)
        if wd[i] > 0.0 && (th[i] - wd[i] <= 0.0 || th[i] + wd[i] > 180.0)
            throw(
                ArgumentError(
                    "acceptance window $(th[i]) +- $(wd[i]) deg is not inside (0, 180] deg"
                )
            )
        end
    end
    return nothing
end

"""
    EnergyConvolution

Quadrature offsets in MeV and normalized weights for 1-D Gaussian energy convolution.
"""
struct EnergyConvolution
    delta_energy_mev::Union{Vector{Float64}, Matrix{Float64}}
    weight::Union{Vector{Float64}, Matrix{Float64}}
end

"""
    energy_convolution(sigma_mev; n_points=8) -> EnergyConvolution

Build Gauss-Hermite quadrature nodes and weights for Gaussian energy spread `sigma_mev`.
"""
function energy_convolution(sigma_mev::Real; n_points::Integer = 8)
    s = Float64(sigma_mev)
    s >= 0.0 || throw(ArgumentError("sigma_mev must be non-negative"))
    s == 0.0 && return EnergyConvolution([0.0], [1.0])
    np = Int(n_points)
    np >= 1 || throw(ArgumentError("n_points must be positive"))
    nodes, weights = gauss_hermite_prob(np)
    return EnergyConvolution(s .* nodes, weights)
end

function energy_convolution(sigma_mev::AbstractArray; n_points::Integer = 8)
    ndims(sigma_mev) == 0 && return energy_convolution(sigma_mev[]; n_points = n_points)
    ndims(sigma_mev) == 1 || throw(ArgumentError("sigma_mev must be a scalar or 1-D array"))
    s = Float64.(collect(sigma_mev))
    any(x -> x < 0.0, s) && throw(ArgumentError("sigma_mev must be non-negative"))
    np = Int(n_points)
    np >= 1 || throw(ArgumentError("n_points must be positive"))
    nodes, weights = gauss_hermite_prob(np)
    delta = s * transpose(nodes)
    w_mat = repeat(transpose(weights), length(s), 1)
    return EnergyConvolution(delta, w_mat)
end

"""
    ResolutionKernel2D

Quadrature offsets (MeV, deg) and normalized weights for a correlated 2-D `(E_x, theta_cm)` kernel.
"""
struct ResolutionKernel2D
    delta_energy_mev::Union{Vector{Float64}, Matrix{Float64}}
    delta_theta_deg::Union{Vector{Float64}, Matrix{Float64}}
    weight::Union{Vector{Float64}, Matrix{Float64}}
end

function _sqrt_cov_2x2(se::Float64, st::Float64, corr::Float64)
    cov = Symmetric([se * se  corr * se * st; corr * se * st  st * st])
    eig = eigen(cov)
    sv = sqrt.(max.(eig.values, 0.0))
    return eig.vectors * Diagonal(sv) * transpose(eig.vectors)
end

"""
    resolution_kernel_2d(sigma_energy_mev, sigma_theta_deg, correlation; n_points=5) -> ResolutionKernel2D

Build tensor-product Gauss-Hermite quadrature for the correlated bivariate normal kernel.
"""
function resolution_kernel_2d(
        sigma_energy_mev::Real,
        sigma_theta_deg::Real,
        correlation::Real;
        n_points::Integer = 5,
    )
    se = Float64(sigma_energy_mev)
    st = Float64(sigma_theta_deg)
    corr = Float64(correlation)
    (se >= 0.0 && st >= 0.0) || throw(ArgumentError("sigma parameters must be non-negative"))
    (-1.0 <= corr <= 1.0) || throw(ArgumentError("correlation must be in [-1, 1]"))
    if se == 0.0 && st == 0.0
        return ResolutionKernel2D([0.0], [0.0], [1.0])
    end
    np = Int(n_points)
    np >= 1 || throw(ArgumentError("n_points must be positive"))
    nodes, w1d = gauss_hermite_prob(np)
    u = [nodes[i] for i in 1:np for j in 1:np]
    v = [nodes[j] for i in 1:np for j in 1:np]
    w = [w1d[i] * w1d[j] for i in 1:np for j in 1:np]
    w ./= sum(w)

    sqrt_cov = _sqrt_cov_2x2(se, st, corr)
    uv = vcat(transpose(u), transpose(v))
    delta = sqrt_cov * uv
    return ResolutionKernel2D(vec(delta[1, :]), vec(delta[2, :]), w)
end

function resolution_kernel_2d(
        sigma_energy_mev,
        sigma_theta_deg,
        correlation;
        n_points::Integer = 5,
    )
    if sigma_energy_mev isa Real && sigma_theta_deg isa Real && correlation isa Real
        return resolution_kernel_2d(
            Float64(sigma_energy_mev),
            Float64(sigma_theta_deg),
            Float64(correlation);
            n_points = n_points,
        )
    end
    to_vec(x) = x isa Real ? [Float64(x)] : (ndims(x) == 0 ? [Float64(x[])] : Float64.(collect(x)))
    for (name, arr) in (
            ("sigma_energy_mev", sigma_energy_mev),
            ("sigma_theta_deg", sigma_theta_deg),
            ("correlation", correlation),
        )
        arr isa AbstractArray && ndims(arr) > 1 && throw(ArgumentError("$(name) must be a scalar or 1-D array"))
    end
    se_v = to_vec(sigma_energy_mev)
    st_v = to_vec(sigma_theta_deg)
    c_v = to_vec(correlation)
    n_data = max(length(se_v), length(st_v), length(c_v))
    for (name, v) in (("sigma_energy_mev", se_v), ("sigma_theta_deg", st_v), ("correlation", c_v))
        (length(v) == 1 || length(v) == n_data) || throw(ArgumentError("$(name) length $(length(v)) cannot broadcast to $(n_data)"))
    end
    se_arr = length(se_v) == 1 ? fill(se_v[1], n_data) : se_v
    st_arr = length(st_v) == 1 ? fill(st_v[1], n_data) : st_v
    c_arr = length(c_v) == 1 ? fill(c_v[1], n_data) : c_v

    (any(x -> x < 0.0, se_arr) || any(x -> x < 0.0, st_arr)) &&
        throw(ArgumentError("sigma parameters must be non-negative"))
    any(x -> x < -1.0 || x > 1.0, c_arr) &&
        throw(ArgumentError("correlation must be in [-1, 1]"))
    np = Int(n_points)
    np >= 1 || throw(ArgumentError("n_points must be positive"))

    nodes, w1d = gauss_hermite_prob(np)
    u = [nodes[i] for i in 1:np for j in 1:np]
    v = [nodes[j] for i in 1:np for j in 1:np]
    w_ref = [w1d[i] * w1d[j] for i in 1:np for j in 1:np]
    w_ref ./= sum(w_ref)
    uv = vcat(transpose(u), transpose(v))
    nq = np * np

    de = Matrix{Float64}(undef, n_data, nq)
    dt = Matrix{Float64}(undef, n_data, nq)
    w_mat = repeat(transpose(w_ref), n_data, 1)
    for idx in 1:n_data
        delta = _sqrt_cov_2x2(se_arr[idx], st_arr[idx], c_arr[idx]) * uv
        de[idx, :] = delta[1, :]
        dt[idx, :] = delta[2, :]
    end
    return ResolutionKernel2D(de, dt, w_mat)
end

"""
    TTIKResolution

Output of `ttik_resolution`: `(sigma_energy_mev, sigma_theta_deg, correlation, theta_cm_deg)`.
"""
struct TTIKResolution
    sigma_energy_mev::Vector{Float64}
    sigma_theta_deg::Vector{Float64}
    correlation::Vector{Float64}
    theta_cm_deg::Vector{Float64}
end

"""
    ttik_resolution(e_cm_mev, theta_lab_deg; beam_mass_amu, target_mass_amu, theta_lab_sigma_deg, recoil_energy_sigma_rel=0.0, extra_energy_sigma_mev=0.0) -> TTIKResolution

Derive correlated `(sigma_E, sigma_theta, correlation)` parameters for
thick-target inverse kinematics from laboratory measurement uncertainties.
"""
function ttik_resolution(
        e_cm_mev,
        theta_lab_deg;
        beam_mass_amu::Real,
        target_mass_amu::Real,
        theta_lab_sigma_deg,
        recoil_energy_sigma_rel = 0.0,
        extra_energy_sigma_mev = 0.0,
    )
    (Float64(beam_mass_amu) > 0.0 && Float64(target_mass_amu) > 0.0) ||
        throw(ArgumentError("beam_mass_amu and target_mass_amu must be positive"))
    to_vec(x) = x isa Real ? [Float64(x)] : Float64.(collect(x))
    e_v = to_vec(e_cm_mev)
    th_v = to_vec(theta_lab_deg)
    st_v = to_vec(theta_lab_sigma_deg)
    rel_v = to_vec(recoil_energy_sigma_rel)
    ext_v = to_vec(extra_energy_sigma_mev)

    n = max(length(e_v), length(th_v), length(st_v), length(rel_v), length(ext_v))
    for v in (e_v, th_v, st_v, rel_v, ext_v)
        (length(v) == 1 || length(v) == n) || throw(ArgumentError("input arrays cannot broadcast to $(n)"))
    end
    bcast(v) = length(v) == 1 ? fill(v[1], n) : v
    e_cm = bcast(e_v)
    theta_lab = bcast(th_v)
    sigma_theta_lab = bcast(st_v)
    rel = bcast(rel_v)
    extra = bcast(ext_v)

    any(x -> x < 0.0, e_cm) && throw(ArgumentError("e_cm_mev must be non-negative"))
    any(x -> x < 0.0 || x >= 90.0, theta_lab) &&
        throw(ArgumentError("theta_lab_deg must be in [0, 90)"))
    any(x -> x < 0.0, sigma_theta_lab) &&
        throw(ArgumentError("theta_lab_sigma_deg must be non-negative"))
    (any(x -> x < 0.0, rel) || any(x -> x < 0.0, extra)) &&
        throw(ArgumentError("energy sigma contributions must be non-negative"))

    theta_lab_rad = deg2rad.(theta_lab)
    sigma_theta_lab_rad = deg2rad.(sigma_theta_lab)

    from_recoil = rel .* e_cm
    coupling = 2.0 .* e_cm .* tan.(theta_lab_rad)
    from_angle = coupling .* sigma_theta_lab_rad
    sigma_energy = sqrt.(from_recoil .^ 2 .+ from_angle .^ 2 .+ extra .^ 2)
    sigma_theta_cm_deg = rad2deg.(2.0 .* sigma_theta_lab_rad)

    corr = [se > 0.0 ? -fa / se : 0.0 for (se, fa) in zip(sigma_energy, from_angle)]
    theta_cm = 180.0 .- 2.0 .* theta_lab
    return TTIKResolution(sigma_energy, sigma_theta_cm_deg, corr, theta_cm)
end
