# Exact discrete angular-momentum bookkeeping.
# Doubled non-negative integers prevent floating-point half-integers.

"""
    Parity

Multiplicative parity sign (`NEGATIVE = -1`, `POSITIVE = 1`).
"""
@enum Parity::Int8 begin
    NEGATIVE = -1
    POSITIVE = 1
end

function _validate_twice_angular_momentum(name::AbstractString, value::Integer)
    if value isa Bool
        throw(TypeError(:_validate_twice_angular_momentum, name, Integer, value))
    end
    if value < 0
        throw(ArgumentError("$(name) must be non-negative"))
    end
    return Int(value)
end

function _validate_ell(ell::Integer)
    if ell isa Bool
        throw(TypeError(:_validate_ell, "ell", Integer, ell))
    end
    if ell < 0
        throw(ArgumentError("ell must be non-negative"))
    end
    return Int(ell)
end

"""
    SpinParity(twice_j::Integer, parity::Parity)

Total angular momentum (stored as `2J`) and parity sector.
"""
struct SpinParity
    twice_j::Int
    parity::Parity

    function SpinParity(twice_j::Integer, parity::Parity)
        tj = _validate_twice_angular_momentum("twice_j", twice_j)
        return new(tj, parity)
    end
end

"""
    coupled_twice_j(twice_j1::Integer, twice_j2::Integer) -> Vector{Int}

Return all allowed values of `2J` from coupling `j1` and `j2`.
"""
function coupled_twice_j(twice_j1::Integer, twice_j2::Integer)
    j1 = _validate_twice_angular_momentum("twice_j1", twice_j1)
    j2 = _validate_twice_angular_momentum("twice_j2", twice_j2)
    return collect(abs(j1 - j2):2:(j1 + j2))
end

"""
    channel_parity(projectile_parity::Parity, target_parity::Parity, ell::Integer) -> Parity

Return `pi_projectile * pi_target * (-1)^ell`.
"""
function channel_parity(projectile_parity::Parity, target_parity::Parity, ell::Integer)
    l = _validate_ell(ell)
    orbital_sign = isodd(l) ? -1 : 1
    return Parity(Int(projectile_parity) * Int(target_parity) * orbital_sign)
end

"""
    is_allowed_channel(projectile_twice_spin, target_twice_spin, projectile_parity, target_parity, twice_channel_spin, ell, sector) -> Bool

Check whether a channel obeys spin triangles and parity for `sector`.
"""
function is_allowed_channel(
        projectile_twice_spin::Integer,
        target_twice_spin::Integer,
        projectile_parity::Parity,
        target_parity::Parity,
        twice_channel_spin::Integer,
        ell::Integer,
        sector::SpinParity,
    )
    p2s = _validate_twice_angular_momentum("projectile_twice_spin", projectile_twice_spin)
    t2s = _validate_twice_angular_momentum("target_twice_spin", target_twice_spin)
    c2s = _validate_twice_angular_momentum("twice_channel_spin", twice_channel_spin)
    l = _validate_ell(ell)

    if !(c2s in coupled_twice_j(p2s, t2s))
        return false
    end
    if !(sector.twice_j in coupled_twice_j(c2s, 2 * l))
        return false
    end
    return sector.parity === channel_parity(projectile_parity, target_parity, l)
end

function _parse_twice(value::AbstractString, name::AbstractString)
    text = strip(value)
    if occursin('/', text)
        parts = split(text, '/'; limit = 2)
        numerator = tryparse(Int, parts[1])
        denominator = tryparse(Int, parts[2])
        if numerator === nothing || denominator === nothing
            throw(ArgumentError("$(name) must look like '1/2', got $(repr(value))"))
        end
        if denominator != 2
            throw(ArgumentError("$(name) fraction must have denominator 2, got $(repr(value))"))
        end
        twice = numerator
    else
        parsed = tryparse(Int, text)
        if parsed === nothing
            throw(ArgumentError("$(name) must be an integer or 'n/2', got $(repr(value))"))
        end
        twice = 2 * parsed
    end
    if twice < 0
        throw(ArgumentError("$(name) must be non-negative, got $(repr(value))"))
    end
    return twice
end

"""
    parse_jpi(text::AbstractString) -> SpinParity

Parse a spin-parity label such as `"1/2-"`, `"3/2+"`, or `"0+"`.
"""
function parse_jpi(text::AbstractString)
    if isempty(text)
        throw(ArgumentError("jpi must be a non-empty string"))
    end
    sign_char = text[end]
    if sign_char != '+' && sign_char != '-'
        throw(ArgumentError("jpi must end in '+' or '-', got $(repr(text))"))
    end
    parity = sign_char == '+' ? POSITIVE : NEGATIVE
    body = SubString(text, firstindex(text), prevind(text, lastindex(text)))
    return SpinParity(_parse_twice(body, "jpi"), parity)
end

"""
    format_jpi(jpi::SpinParity) -> String

Format a `SpinParity` as a string such as `"3/2-"` or `"0+"`.
"""
function format_jpi(jpi::SpinParity)
    tj = jpi.twice_j
    j_str = iseven(tj) ? string(tj ÷ 2) : string(tj, "/2")
    p_str = jpi.parity === POSITIVE ? "+" : "-"
    return string(j_str, p_str)
end
