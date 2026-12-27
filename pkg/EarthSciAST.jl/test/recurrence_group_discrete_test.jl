# Recurrence groups (esm-spec §4.3.1.2) filled in the discrete caches, and the
# build options that change HOW the stacked sweep is written but never what it
# computes (src/tree_walk/recurrence_group.jl, recurrence_sweep.jl, build.jl):
#
#   * ESS_RECURRENCE_GROUP_TEMPORARIES=1 — a member that no equation outside its
#     group reads is not stored (it has no cache of its own);
#   * ESS_RECURRENCE_GROUP_FUSE=1 — two groups over one frame, the second reading
#     the first only at the cell being written, are swept as one;
#   * ESS_DISCRETE_SLICE_ALIAS=0 — a member's cache is a copy of its slice of the
#     stacked array (the default shares the stacked array's memory);
#   * ESS_RECURRENCE_SWEEP=cell — the first writing of the loop;
#   * a condition common to every member that does not vary along the lane is
#     tested once per lane.
#
# The document is a tridiagonal (Thomas) solve per lane: forward elimination in
# two groups {den, cp} and {hm, rr}, back substitution as a recurrence on the
# reversed axis, all derived from a live buffer `src`, so every array is a
# discrete cache. Every option must give the default's values to the bit, and
# the default must be the solve.

using Test
using EarthSciAST
using JSON3

const _RG = EarthSciAST

_rg_o(op, a...) = Dict{String, Any}("op" => op, "args" => Any[a...])
_rg_idx(a, i...) = Dict{String, Any}("op" => "index", "args" => Any[a, i...])
_rg_faq2(body) = Dict{String, Any}(
    "op" => "faq", "args" => Any[], "output_idx" => ["k", "w"],
    "ranges" => Dict{String, Any}("k" => Dict("from" => "pts"), "w" => Dict("from" => "lanes")),
    "expr" => body
)
_rg_faq1(body) = Dict{String, Any}(
    "op" => "faq", "args" => Any[], "output_idx" => ["w"],
    "ranges" => Dict{String, Any}("w" => Dict("from" => "lanes")),
    "expr" => body
)

const _RG_A = -1.0      # sub-diagonal
const _RG_C = -1.5      # super-diagonal

# `guard`: every member of the solve is `ifelse(g[w] > 0.5, 0, …)`, with
# `g[w] = 1` where the lane's buffer value exceeds 10 (a lane that is skipped).
function _rg_doc(n::Int, m::Int; guard::Bool = false)
    km1 = _rg_o("-", "k", 1)
    rev = _rg_o("-", n + 1, "k")
    wrap(body) = guard ? _rg_o("ifelse", _rg_o(">", _rg_idx("g", "w"), 0.5), 0.0, body) : body
    B = _rg_o(
        "+", _rg_o("+", 4.0, _rg_o("*", 0.5, "k")),
        _rg_o("+", _rg_o("*", 0.1, "w"), _rg_idx("src", "w"))
    )
    H = _rg_o(
        "+", _rg_o("sin", _rg_o("+", _rg_o("*", 0.7, "k"), _rg_o("*", 0.3, "w"))),
        _rg_idx("src", "w")
    )
    den = _rg_o(
        "ifelse", _rg_o("<=", "k", 1), _rg_idx("B", "k", "w"),
        _rg_o("-", _rg_idx("B", "k", "w"), _rg_o("*", _RG_A, _rg_idx("cp", km1, "w")))
    )
    cp = _rg_o("/", _RG_C, _rg_idx("den", "k", "w"))
    hm = _rg_o(
        "ifelse", _rg_o("<=", "k", 1), _rg_idx("Hh", "k", "w"),
        _rg_o("-", _rg_idx("Hh", "k", "w"), _rg_o("*", _RG_A, _rg_idx("rr", km1, "w")))
    )
    rr = _rg_o("/", _rg_idx("hm", "k", "w"), _rg_idx("den", "k", "w"))
    x = _rg_o(
        "ifelse", _rg_o("<=", "k", 1), _rg_idx("rr", n, "w"),
        _rg_o(
            "-", _rg_idx("rr", rev, "w"),
            _rg_o("*", _rg_idx("cp", rev, "w"), _rg_idx("x", km1, "w"))
        )
    )
    shaped() = Dict{String, Any}("type" => "unknown", "shape" => ["pts", "lanes"], "units" => "1")
    vars = Dict{String, Any}(
        "u" => Dict{String, Any}(
            "type" => "unknown", "shape" => ["lanes"], "units" => "1", "default" => 1.0
        ),
        "B" => shaped(), "Hh" => shaped(), "den" => shaped(), "cp" => shaped(),
        "hm" => shaped(), "rr" => shaped(), "x" => shaped()
    )
    eqs = Any[
        Dict{String, Any}("lhs" => "B", "rhs" => _rg_faq2(B)),
        Dict{String, Any}("lhs" => "Hh", "rhs" => _rg_faq2(H)),
        Dict{String, Any}("lhs" => "den", "rhs" => _rg_faq2(wrap(den))),
        Dict{String, Any}("lhs" => "cp", "rhs" => _rg_faq2(wrap(cp))),
        Dict{String, Any}("lhs" => "hm", "rhs" => _rg_faq2(wrap(hm))),
        Dict{String, Any}("lhs" => "rr", "rhs" => _rg_faq2(wrap(rr))),
        Dict{String, Any}("lhs" => "x", "rhs" => _rg_faq2(wrap(x))),
        Dict{String, Any}(
            "lhs" => _rg_faq1(
                Dict{String, Any}("op" => "D", "args" => Any[_rg_idx("u", "w")], "wrt" => "t")
            ),
            "rhs" => _rg_faq1(
                _rg_o("+", _rg_o("*", -0.5, _rg_idx("u", "w")), _rg_idx("x", n, "w"))
            )
        ),
    ]
    if guard
        vars["g"] = Dict{String, Any}("type" => "unknown", "shape" => ["lanes"], "units" => "1")
        pushfirst!(
            eqs, Dict{String, Any}(
                "lhs" => "g",
                "rhs" => _rg_faq1(_rg_o("ifelse", _rg_o(">", _rg_idx("src", "w"), 10.0), 1.0, 0.0))
            )
        )
    end
    return Dict{String, Any}(
        "esm" => "2.0.0", "metadata" => Dict("name" => "RecurGroupDiscrete"),
        "index_sets" => Dict(
            "pts" => Dict("kind" => "interval", "size" => n),
            "lanes" => Dict("kind" => "interval", "size" => m)
        ),
        "models" => Dict("M" => Dict{String, Any}("variables" => vars, "equations" => eqs))
    )
end

# The same solve by hand, in the document's order of operations. x[q, w] is the
# solution at point n + 1 - q.
function _rg_ref(n::Int, m::Int, src; guard::Bool = false)
    x = zeros(n, m); cp = zeros(n, m); rr = zeros(n, m)
    for w in 1:m
        guard && src[w] > 10.0 && continue
        for k in 1:n
            b = (4.0 + 0.5 * k) + (0.1 * w + src[w])
            h = sin(0.7 * k + 0.3 * w) + src[w]
            den = k <= 1 ? b : b - _RG_A * cp[k - 1, w]
            cp[k, w] = _RG_C / den
            hm = k <= 1 ? h : h - _RG_A * rr[k - 1, w]
            rr[k, w] = hm / den
        end
        for q in 1:n
            x[q, w] = q <= 1 ? rr[n, w] : rr[n + 1 - q, w] - cp[n + 1 - q, w] * x[q - 1, w]
        end
    end
    return (x = x, cp = cp, rr = rr)
end

# The lane's system solved densely.
function _rg_dense(n::Int, w::Int, s::Float64)
    A = zeros(n, n)
    for k in 1:n
        A[k, k] = (4.0 + 0.5 * k) + (0.1 * w + s)
        k > 1 && (A[k, k - 1] = _RG_A)
        k < n && (A[k, k + 1] = _RG_C)
    end
    return A \ [sin(0.7 * k + 0.3 * w) + s for k in 1:n]
end

_rg_key(dm, name) = let ks = [k for k in keys(dm.caches) if k == name || endswith(k, "." * name)]
    isempty(ks) ? nothing : only(ks)
end
_rg_cache(dm, name) = dm.caches[_rg_key(dm, name)]
_rg_stacked(dm) = sort!([k for k in keys(dm.caches) if startswith(k, "__esm_recurrence_group__")])
_rg_bits(x) = reinterpret(UInt64, vec(collect(Float64, x)))
_rg_inside(c, S) = pointer(S) <= pointer(c) < pointer(S) + sizeof(S)

function _rg_build(n, m, src; guard::Bool = false, env = Pair{String, String}[])
    return withenv(env...) do
        dm = _RG.DiscreteMaterializer()
        ics = Dict{String, Float64}("u[$w]" => 1.0 for w in 1:m)
        f!, u0, p, _, vm = _RG._build_evaluator(
            _RG.load_string(JSON3.write(_rg_doc(n, m; guard = guard)));
            compiler = :native, initial_conditions = ics,
            param_arrays = Dict("src" => src), materialize_out = dm
        )
        du = zero(u0)
        f!(du, u0, p, 0.0)
        (dm = dm, du = [du[vm["u[$w]"]] for w in 1:m], f! = f!, u0 = u0, p = p, vm = vm)
    end
end

const _RG_OPTIONS = [
    "previous member values" => ["ESS_RECURRENCE_GROUP_CARRY" => "1"],
    "previous values with fusion" => ["ESS_RECURRENCE_GROUP_CARRY" => "1",
        "ESS_RECURRENCE_GROUP_TEMPORARIES" => "1", "ESS_RECURRENCE_GROUP_FUSE" => "1"],
    "temporaries" => ["ESS_RECURRENCE_GROUP_TEMPORARIES" => "1"],
    "temporaries + fusion" => ["ESS_RECURRENCE_GROUP_TEMPORARIES" => "1", "ESS_RECURRENCE_GROUP_FUSE" => "1"],
    "fusion alone" => ["ESS_RECURRENCE_GROUP_FUSE" => "1"],
    "slices copied" => ["ESS_DISCRETE_SLICE_ALIAS" => "0"],
    "first writing of the loop" => ["ESS_RECURRENCE_SWEEP" => "cell"],
]

@testset "recurrence groups in the discrete caches" begin
    n, m = 9, 4
    src0 = [0.3 + 0.05 * w for w in 1:m]

    @testset "the default is the solve" begin
        src = copy(src0)
        b = _rg_build(n, m, src)
        ref = _rg_ref(n, m, src)
        for name in ("x", "cp", "rr")
            @test size(_rg_cache(b.dm, name)) == (n, m)
            @test _rg_cache(b.dm, name) ≈ getfield(ref, Symbol(name)) rtol = 1.0e-13
        end
        for w in 1:m
            sol = _rg_dense(n, w, src[w])
            @test _rg_cache(b.dm, "x")[:, w] ≈ reverse(sol) rtol = 1.0e-12
            @test b.du[w] ≈ -0.5 + sol[1] rtol = 1.0e-12
        end
        # Two groups, each one stacked array; every member a slice of its
        # group's array that shares its memory.
        st = _rg_stacked(b.dm)
        @test length(st) == 2
        for name in ("den", "cp", "hm", "rr")
            @test _rg_key(b.dm, name) !== nothing
            @test count(S -> _rg_inside(_rg_cache(b.dm, name), b.dm.caches[S]), st) == 1
        end
    end

    @testset "$label: the default's values, to the bit" for (label, env) in _RG_OPTIONS
        src = copy(src0)
        a = _rg_build(n, m, src)
        b = _rg_build(n, m, src; env = env)
        for name in ("x", "cp", "rr")
            @test _rg_bits(_rg_cache(b.dm, name)) == _rg_bits(_rg_cache(a.dm, name))
        end
        @test _rg_bits(b.du) == _rg_bits(a.du)
        # A refresh of the live buffer reaches both alike.
        src .= [1.1, 0.2, 0.7, 0.4]
        a.dm.materialize!(); b.dm.materialize!()
        @test _rg_cache(a.dm, "x") ≈ _rg_ref(n, m, src).x rtol = 1.0e-13
        @test _rg_bits(_rg_cache(b.dm, "x")) == _rg_bits(_rg_cache(a.dm, "x"))
    end

    @testset "what each option changes in the build" begin
        src = copy(src0)
        temps = _rg_build(n, m, src; env = _RG_OPTIONS[1][2])
        # `hm` is read by `rr` only, inside its group: not stored. `den` is read
        # by the other group, so it stays while the groups are apart.
        @test _rg_key(temps.dm, "hm") === nothing
        @test _rg_key(temps.dm, "den") !== nothing
        @test length(_rg_stacked(temps.dm)) == 2
        fused = _rg_build(n, m, src; env = _RG_OPTIONS[2][2])
        # Swept as one group, `den` too is read inside the group only.
        @test length(_rg_stacked(fused.dm)) == 1
        @test _rg_key(fused.dm, "hm") === nothing
        @test _rg_key(fused.dm, "den") === nothing
        @test _rg_key(fused.dm, "cp") !== nothing && _rg_key(fused.dm, "rr") !== nothing
        # Fusion without the temporaries keeps every member's cache.
        fuse_only = _rg_build(n, m, src; env = _RG_OPTIONS[3][2])
        @test length(_rg_stacked(fuse_only.dm)) == 1
        @test all(name -> _rg_key(fuse_only.dm, name) !== nothing, ("den", "cp", "hm", "rr"))
        # Copies: no member's cache lies in a stacked array.
        copied = _rg_build(n, m, src; env = _RG_OPTIONS[4][2])
        st = _rg_stacked(copied.dm)
        @test !any(
            _rg_inside(_rg_cache(copied.dm, name), copied.dm.caches[S])
                for name in ("den", "cp", "hm", "rr"), S in st
        )
    end

    @testset "a condition common to the members skips its lanes ($label)" for (label, env) in
        vcat(["default" => Pair{String, String}[]], _RG_OPTIONS)
        src = copy(src0)
        src[2] = 20.0                        # lane 2 is skipped
        g = _rg_build(n, m, src; guard = true, env = env)
        ref = _rg_ref(n, m, src; guard = true)
        @test all(==(0.0), _rg_cache(g.dm, "x")[:, 2])
        @test _rg_cache(g.dm, "x") ≈ ref.x rtol = 1.0e-13
        # The lanes that are not skipped carry the unguarded document's values.
        plain = _rg_build(n, m, src)
        for w in (1, 3, 4)
            @test _rg_bits(_rg_cache(g.dm, "x")[:, w]) == _rg_bits(_rg_cache(plain.dm, "x")[:, w])
        end
        # The condition is read at every fill: another lane after a refresh.
        src[2] = 0.35; src[4] = 30.0
        g.dm.materialize!()
        ref2 = _rg_ref(n, m, src; guard = true)
        @test all(==(0.0), _rg_cache(g.dm, "x")[:, 4])
        @test _rg_cache(g.dm, "x") ≈ ref2.x rtol = 1.0e-13
        @test any(!=(0.0), _rg_cache(g.dm, "x")[:, 2])
    end
end
