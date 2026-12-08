using Test
using Resonax

const COULOMB_FIXTURES_DIR = joinpath(@__DIR__, "..", "fixtures", "coulomb")

struct CoulombRefValue
    fc::ComplexF64
    gc::ComplexF64
    fcp::Union{Nothing, ComplexF64}
    gcp::Union{Nothing, ComplexF64}
end

struct CoulombRefCase
    x::ComplexF64
    eta::ComplexF64
    zlmin::ComplexF64
    kfn::Int
    whit::Bool
    note::String
    values::Dict{Float64, CoulombRefValue}
end

_fortran_float(tok::AbstractString) = parse(Float64, replace(strip(tok), 'D' => 'E'))

function parse_test_in(path::AbstractString)
    inputs = Tuple{ComplexF64, ComplexF64, ComplexF64, Int, Bool, String}[]
    pat = r"^\(\s*([^,]+),\s*([^)]+)\)\s*,\s*\(\s*([^,]+),\s*([^)]+)\)\s*,\s*\(\s*([^,]+),\s*([^)]+)\)\s*,\s*\d+\s*,\s*-?\d+\s*,\s*(-?\d+)\s*,\s*([FT])\s*,\s*'([^']*)'"
    for line in eachline(path)
        m = match(pat, line)
        m === nothing && continue
        kfn = parse(Int, m.captures[7])
        whit = m.captures[8] == "T"
        note = strip(m.captures[9])
        x = ComplexF64(parse(Float64, m.captures[1]), parse(Float64, m.captures[2]))
        eta = ComplexF64(parse(Float64, m.captures[3]), parse(Float64, m.captures[4]))
        zlmin = ComplexF64(parse(Float64, m.captures[5]), parse(Float64, m.captures[6]))
        isempty(note) && x == 0 && eta == 0 && zlmin == 0 && continue
        push!(inputs, (x, eta, zlmin, kfn, whit, note))
    end
    return inputs
end

function parse_test_coulcc_out(out_path::AbstractString, in_path::AbstractString)
    in_rows = parse_test_in(in_path)
    cases = CoulombRefCase[]
    header_re = r"^0X =\s*([-\d.]+)\s*([-\d.]+),\s*ETA =\s*([-\d.]+)\s*([-\d.]+),\s*ZLMIN =\s*([-\d.]+)\s*([-\d.]+)\s+NL=\s*(\d+)\s+MODE =\s*(-?\d+)\s+KFN =\s*(-?\d+)\s+(.*)$"
    zl_re = r"^ ZL =\s*([-\d.]+)\s+([-\d.]+) :: FC = \S+\s*=\s*([-\dD.+]+)\s+([-\dD.+]+),\s*GC = \S+\s*=\s*([-\dD.+]+)\s+([-\dD.+]+)$"
    deriv_re = r"^\s+FC'=\s*([-\dD.+]+)\s+([-\dD.+]+),\s*GC' =\s*([-\dD.+]+)\s+([-\dD.+]+)$"

    current = nothing
    last_zl = nothing
    block_idx = 0

    for line in eachline(out_path)
        hm = match(header_re, line)
        if hm !== nothing
            block_idx += 1
            x, eta, zlmin, kfn, whit, _ = in_rows[block_idx]
            note = strip(hm.captures[10])
            current = CoulombRefCase(x, eta, zlmin, kfn, whit, note, Dict{Float64, CoulombRefValue}())
            push!(cases, current)
            last_zl = nothing
            continue
        end
        zm = match(zl_re, line)
        if zm !== nothing && current !== nothing
            zlr = parse(Float64, zm.captures[1])
            fc = ComplexF64(_fortran_float(zm.captures[3]), _fortran_float(zm.captures[4]))
            gc = ComplexF64(_fortran_float(zm.captures[5]), _fortran_float(zm.captures[6]))
            current.values[zlr] = CoulombRefValue(fc, gc, nothing, nothing)
            last_zl = zlr
            continue
        end
        dm = match(deriv_re, line)
        if dm !== nothing && current !== nothing && last_zl !== nothing
            fcp = ComplexF64(_fortran_float(dm.captures[1]), _fortran_float(dm.captures[2]))
            gcp = ComplexF64(_fortran_float(dm.captures[3]), _fortran_float(dm.captures[4]))
            prev = current.values[last_zl]
            current.values[last_zl] = CoulombRefValue(prev.fc, prev.gc, fcp, gcp)
        end
    end
    return cases
end

@testset "COULCC CPC certification suite via Arblib" begin
    cases = parse_test_coulcc_out(
        joinpath(COULOMB_FIXTURES_DIR, "test-coulcc.out"),
        joinpath(COULOMB_FIXTURES_DIR, "test.in"),
    )
    @test length(cases) == 44

    n_real = 0
    n_complex = 0
    for c in cases
        (c.kfn == 0 || c.kfn == -1) || continue
        c.whit && continue
        isempty(c.values) && continue

        is_real_case = imag(c.x) == 0.0 && imag(c.eta) == 0.0 && imag(c.zlmin) == 0.0
        for (zl_real, expected) in c.values
            l_val = c.zlmin + round(zl_real - real(c.zlmin))
            if is_real_case
                n_real += 1
                fc, gc, fcp, gcp = coulomb_functions(real(c.x), real(c.eta), zl_real, 1)
                rel = (real(c.x) == 1920.0 && real(c.eta) == 1000.0) ? 2.0e-5 : 1.0e-9
                @test isapprox(fc[1], real(expected.fc); rtol = rel, atol = 1.0e-300)
                @test isapprox(gc[1], real(expected.gc); rtol = rel, atol = 1.0e-300)
                if expected.fcp !== nothing
                    @test isapprox(fcp[1], real(expected.fcp); rtol = rel, atol = 1.0e-300)
                end
                if expected.gcp !== nothing
                    @test isapprox(gcp[1], real(expected.gcp); rtol = rel, atol = 1.0e-300)
                end
                # Arblib resolves (1920, 1000) to full 50-digit mpmath truth.
                if real(c.x) == 1920.0 && real(c.eta) == 1000.0
                    @test isapprox(fc[1], 2.24933065844072e-5; rtol = 1.0e-12)
                end
            else
                n_complex += 1
                fc, gc, fcp, gcp = coulomb_functions_complex(c.x, c.eta, l_val)
                # COULCC itself prints RERR = 5.6E-07 on TAKEMASA 1.6.
                rel_c = (c.note == "TAKEMASA 1.6") ? 5.0e-6 : 1.0e-9
                @test isapprox(fc, expected.fc; rtol = rel_c, atol = 1.0e-300)
                @test isapprox(gc, expected.gc; rtol = rel_c, atol = 1.0e-300)
                if expected.fcp !== nothing
                    @test isapprox(fcp, expected.fcp; rtol = rel_c, atol = 1.0e-300)
                end
                if expected.gcp !== nothing
                    @test isapprox(gcp, expected.gcp; rtol = rel_c, atol = 1.0e-300)
                end
                if c.note == "TAKEMASA 1.6"
                    @test isapprox(fc, -15.99773815035187 + 15.167520218369397im; rtol = 1.0e-12)
                    @test isapprox(gc, -15.188363178273754 - 15.977338407310224im; rtol = 1.0e-12)
                end
            end
        end
    end
    @test n_real >= 18
    @test n_complex >= 6
end
