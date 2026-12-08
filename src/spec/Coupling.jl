# Exact discrete angular-momentum coupling coefficients backed by WignerSymbols.jl.
# References:
# - Lane & Thomas (1958) Rev. Mod. Phys. 30, 257 (primary angular reference).
# - Blatt & Biedenharn (1952) Rev. Mod. Phys. 24, 258 with Huby (1954) Z-bar.
# - Condon-Shortley phase convention.

function _validate_twice_projection(name::AbstractString, twice_m::Integer, twice_j::Integer)
    if twice_m isa Bool
        throw(TypeError(:_validate_twice_projection, name, Integer, twice_m))
    end
    tm = Int(twice_m)
    tj = Int(twice_j)
    if abs(tm) > tj
        throw(ArgumentError("|$(name)|=$(abs(tm)) cannot exceed twice_j=$(tj)"))
    end
    if !iseven(tm + tj)
        throw(ArgumentError("$(name) and twice_j must have the same parity"))
    end
    return tm
end

function _triangle_ok(tj1::Int, tj2::Int, tj3::Int)
    return abs(tj1 - tj2) <= tj3 <= (tj1 + tj2) && iseven(tj1 + tj2 + tj3)
end

"""
    clebsch_gordan_exact(twice_j1, twice_j2, twice_j3, twice_m1, twice_m2, twice_m3) -> Float64

Exact Clebsch-Gordan coefficient `<j1 m1 j2 m2 | j3 m3>` from doubled integers.
"""
function clebsch_gordan_exact(
        twice_j1::Integer,
        twice_j2::Integer,
        twice_j3::Integer,
        twice_m1::Integer,
        twice_m2::Integer,
        twice_m3::Integer,
    )
    j1 = _validate_twice_angular_momentum("twice_j1", twice_j1)
    j2 = _validate_twice_angular_momentum("twice_j2", twice_j2)
    j3 = _validate_twice_angular_momentum("twice_j3", twice_j3)
    m1 = _validate_twice_projection("twice_m1", twice_m1, j1)
    m2 = _validate_twice_projection("twice_m2", twice_m2, j2)
    m3 = _validate_twice_projection("twice_m3", twice_m3, j3)

    if m1 + m2 != m3 || !_triangle_ok(j1, j2, j3)
        return 0.0
    end
    val = WignerSymbols.clebschgordan(j1 // 2, m1 // 2, j2 // 2, m2 // 2, j3 // 2, m3 // 2)
    return Float64(val)
end

"""
    wigner_3j_exact(twice_j1, twice_j2, twice_j3, twice_m1, twice_m2, twice_m3) -> Float64

Exact Wigner 3j symbol `(j1 j2 j3 / m1 m2 m3)` from doubled integers.
"""
function wigner_3j_exact(
        twice_j1::Integer,
        twice_j2::Integer,
        twice_j3::Integer,
        twice_m1::Integer,
        twice_m2::Integer,
        twice_m3::Integer,
    )
    j1 = _validate_twice_angular_momentum("twice_j1", twice_j1)
    j2 = _validate_twice_angular_momentum("twice_j2", twice_j2)
    j3 = _validate_twice_angular_momentum("twice_j3", twice_j3)
    m1 = _validate_twice_projection("twice_m1", twice_m1, j1)
    m2 = _validate_twice_projection("twice_m2", twice_m2, j2)
    m3 = _validate_twice_projection("twice_m3", twice_m3, j3)

    if m1 + m2 + m3 != 0 || !_triangle_ok(j1, j2, j3)
        return 0.0
    end
    return Float64(WignerSymbols.wigner3j(j1 // 2, j2 // 2, j3 // 2, m1 // 2, m2 // 2, m3 // 2))
end

"""
    wigner_6j_exact(twice_j1, twice_j2, twice_j3, twice_j4, twice_j5, twice_j6) -> Float64

Exact Wigner 6j symbol `{j1 j2 j3 / j4 j5 j6}` from doubled integers.
"""
function wigner_6j_exact(
        twice_j1::Integer,
        twice_j2::Integer,
        twice_j3::Integer,
        twice_j4::Integer,
        twice_j5::Integer,
        twice_j6::Integer,
    )
    j1 = _validate_twice_angular_momentum("twice_j1", twice_j1)
    j2 = _validate_twice_angular_momentum("twice_j2", twice_j2)
    j3 = _validate_twice_angular_momentum("twice_j3", twice_j3)
    j4 = _validate_twice_angular_momentum("twice_j4", twice_j4)
    j5 = _validate_twice_angular_momentum("twice_j5", twice_j5)
    j6 = _validate_twice_angular_momentum("twice_j6", twice_j6)

    if !(
            _triangle_ok(j1, j2, j3) &&
                _triangle_ok(j1, j5, j6) &&
                _triangle_ok(j4, j2, j6) &&
                _triangle_ok(j4, j5, j3)
        )
        return 0.0
    end
    return Float64(WignerSymbols.wigner6j(j1 // 2, j2 // 2, j3 // 2, j4 // 2, j5 // 2, j6 // 2))
end

"""
    wigner_9j_exact(twice_j1, ..., twice_j9) -> Float64

Exact Wigner 9j symbol from doubled integers via exact 6j contraction.
"""
function wigner_9j_exact(
        twice_j1::Integer,
        twice_j2::Integer,
        twice_j3::Integer,
        twice_j4::Integer,
        twice_j5::Integer,
        twice_j6::Integer,
        twice_j7::Integer,
        twice_j8::Integer,
        twice_j9::Integer,
    )
    j1 = _validate_twice_angular_momentum("twice_j1", twice_j1)
    j2 = _validate_twice_angular_momentum("twice_j2", twice_j2)
    j3 = _validate_twice_angular_momentum("twice_j3", twice_j3)
    j4 = _validate_twice_angular_momentum("twice_j4", twice_j4)
    j5 = _validate_twice_angular_momentum("twice_j5", twice_j5)
    j6 = _validate_twice_angular_momentum("twice_j6", twice_j6)
    j7 = _validate_twice_angular_momentum("twice_j7", twice_j7)
    j8 = _validate_twice_angular_momentum("twice_j8", twice_j8)
    j9 = _validate_twice_angular_momentum("twice_j9", twice_j9)

    if !(
            _triangle_ok(j1, j2, j3) &&
                _triangle_ok(j4, j5, j6) &&
                _triangle_ok(j7, j8, j9) &&
                _triangle_ok(j1, j4, j7) &&
                _triangle_ok(j2, j5, j8) &&
                _triangle_ok(j3, j6, j9)
        )
        return 0.0
    end

    tx_min = max(abs(j1 - j9), abs(j4 - j8), abs(j2 - j6))
    tx_max = min(j1 + j9, j4 + j8, j2 + j6)
    tx_min > tx_max && return 0.0

    # Parity of 2x matches j1 + j9 (and j4 + j8, j2 + j6 when triangles hold).
    acc = 0.0
    for tx in tx_min:2:tx_max
        sign_x = iseven(tx) ? 1 : -1
        s1 = WignerSymbols.wigner6j(j1 // 2, j4 // 2, j7 // 2, j8 // 2, j9 // 2, tx // 2)
        s2 = WignerSymbols.wigner6j(j2 // 2, j5 // 2, j8 // 2, j4 // 2, tx // 2, j6 // 2)
        s3 = WignerSymbols.wigner6j(j3 // 2, j6 // 2, j9 // 2, tx // 2, j1 // 2, j2 // 2)
        acc += sign_x * (tx + 1) * Float64(s1 * s2 * s3)
    end
    return acc
end

"""
    racah_w_exact(twice_a, twice_b, twice_c, twice_d, twice_e, twice_f) -> Float64

Exact Racah coefficient `W(a b c d; e f)` from doubled integers.
"""
function racah_w_exact(
        twice_a::Integer,
        twice_b::Integer,
        twice_c::Integer,
        twice_d::Integer,
        twice_e::Integer,
        twice_f::Integer,
    )
    a = _validate_twice_angular_momentum("twice_a", twice_a)
    b = _validate_twice_angular_momentum("twice_b", twice_b)
    c = _validate_twice_angular_momentum("twice_c", twice_c)
    d = _validate_twice_angular_momentum("twice_d", twice_d)
    e = _validate_twice_angular_momentum("twice_e", twice_e)
    f = _validate_twice_angular_momentum("twice_f", twice_f)

    if !(
            _triangle_ok(a, b, e) &&
                _triangle_ok(a, c, f) &&
                _triangle_ok(d, b, f) &&
                _triangle_ok(d, c, e)
        )
        return 0.0
    end
    return Float64(WignerSymbols.racahW(a // 2, b // 2, c // 2, d // 2, e // 2, f // 2))
end

"""
    huby_z_bar_exact(ell1, twice_j1, ell2, twice_j2, twice_s, l_rank) -> Float64

Exact Huby (1954) `Z_bar(l1, J1, l2, J2; s, L)` coefficient from Lane & Thomas Eq. (VIII, 2.11).
"""
function huby_z_bar_exact(
        ell1::Integer,
        twice_j1::Integer,
        ell2::Integer,
        twice_j2::Integer,
        twice_s::Integer,
        l_rank::Integer,
    )
    l1 = _validate_ell(ell1)
    j1 = _validate_twice_angular_momentum("twice_j1", twice_j1)
    l2 = _validate_ell(ell2)
    j2 = _validate_twice_angular_momentum("twice_j2", twice_j2)
    s = _validate_twice_angular_momentum("twice_s", twice_s)
    rk = _validate_ell(l_rank)

    if isodd(l1 + l2 + rk)
        return 0.0
    end
    if !_triangle_ok(2 * l1, 2 * l2, 2 * rk)
        return 0.0
    end
    cg = WignerSymbols.clebschgordan(l1, 0, l2, 0, rk, 0)
    iszero(cg) && return 0.0

    if !(
            _triangle_ok(2 * l1, j1, s) &&
                _triangle_ok(2 * l1, 2 * l2, 2 * rk) &&
                _triangle_ok(j2, j1, 2 * rk) &&
                _triangle_ok(j2, 2 * l2, s)
        )
        return 0.0
    end
    w = WignerSymbols.racahW(l1, j1 // 2, l2, j2 // 2, s // 2, rk)
    iszero(w) && return 0.0

    factor = sqrt((2 * l1 + 1) * (2 * l2 + 1) * (j1 + 1) * (j2 + 1))
    return Float64(factor * Float64(cg * w))
end

"""
    blatt_biedenharn_z_exact(ell1, twice_j1, ell2, twice_j2, twice_s, l_rank) -> Float64

Exact Blatt & Biedenharn (1952) `Z(l1, J1, l2, J2; s, L)` coefficient.
"""
function blatt_biedenharn_z_exact(
        ell1::Integer,
        twice_j1::Integer,
        ell2::Integer,
        twice_j2::Integer,
        twice_s::Integer,
        l_rank::Integer,
    )
    l1 = _validate_ell(ell1)
    l2 = _validate_ell(ell2)
    rk = _validate_ell(l_rank)
    if isodd(l1 + l2 + rk)
        return 0.0
    end
    z_bar = huby_z_bar_exact(l1, twice_j1, l2, twice_j2, twice_s, rk)
    phase = iseven((rk - l1 + l2) ÷ 2) ? 1.0 : -1.0
    return phase * z_bar
end
