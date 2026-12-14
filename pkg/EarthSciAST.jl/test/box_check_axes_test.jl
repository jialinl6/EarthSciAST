# The box check along the axes (stencil_affine.jl, SEPARABLE SUBSCRIPTS).
#
# A lane whose subscripts are not structurally affine has its corner-derived
# affine index map re-checked over the box. When every subscript reads at most
# one loop index the index is a sum of per-axis terms, and the check is exact
# on the D axis lines through the box's first cell: Σ n_d evaluations instead of
# Π n_d. This file pins
#
#   * the two walkers agree on every separable index map (property test), and
#     can disagree on a non-separable one — which is why the classifier matters;
#   * the classifier: one loop index per subscript, nothing it cannot read;
#   * the lowering of a LANE_CONST lane is the same under the axis-line check,
#     the per-cell check and the mode that makes both, on maps that hold and on
#     maps that fail in the interior;
#   * a two-index table subscript whose axis lines all agree but whose interior
#     does not is NOT folded (the unsound outcome the per-cell walk prevents);
#   * end to end: a live-forcing read through clamped and table subscripts
#     equals the per-cell compiler to the bit in every mode, and follows a
#     refresh of the buffer.
using Test
using EarthSciAST
using Random
include("testutils.jl")
const _BA = EarthSciAST

# The lowering decision of a rank-2 LANE_CONST lane reading `arr` at the
# subscripts `subs` (loop names "j", "k") over `box`, with `tables` available to
# the subscripts as named const arrays.
function _ba_lane(arr, subs, box; tables = Dict{String, Any}())
    rec = _BA._LaneRecipe(
        _BA.LANE_CONST, "W", EarthSciAST.ASTExpr[subs...],
        Int[], Int[], arr, ""
    )
    D = length(box)
    return _BA._derive_lane_repl(
        rec, ["j", "k"][1:D], Int[first(r) for r in box], _BA._box_corners(box),
        Bool[length(r) == 1 for r in box],
        0, 0, ones(Int, D), D, Dict{String, Int}(), tables,
        IdDict{Any, Vector{Float64}}(), box
    )
end

# What a lowering IS, in comparable form.
_ba_shape(r) = r isa _BA._LitRepl ? (:lit, r.v) :
    (:acc, r.desc.kind, r.desc.s1, r.desc.s2, r.desc.s3, r.desc.off, copy(r.desc.arr), collect(r.desc.conn))

function _ba_modes(f)
    out = Dict{String, Any}()
    for mode in ("1", "0", "verify")
        out[mode] = withenv(f, "ESS_BOX_CHECK_AXES" => mode)
    end
    return out
end

@testset "box check along the axes for separable subscripts" begin
    @testset "the two walkers agree on every separable index map" begin
        rng = MersenneTwister(20261211)
        nfalse = 0
        for trial in 1:600
            D = rand(rng, 1:3)
            n = rand(rng, 1:6, D)
            box = Tuple(1:n[d] for d in 1:D)
            # per-axis terms: an affine one half of the time, arbitrary data otherwise
            h = [
                rand(rng) < 0.5 ? (c = rand(rng, -3:3); Int[c * x for x in 1:n[d]]) :
                    rand(rng, -4:4, n[d]) for d in 1:D
            ]
            lin(l) = 1 + sum(h[d][l[d]] for d in 1:D)
            rep = ones(Int, D)
            s = Int[n[d] > 1 ? lin(setindex!(copy(rep), 2, d)) - lin(rep) : 0 for d in 1:D]
            off = lin(rep)
            pred(l) = off + sum((l[d] - 1) * s[d] for d in 1:D) == lin(l)
            full = _BA._holds_on_box(pred, box, D)
            @test _BA._holds_on_axes(pred, box, D, rep) == full
            nfalse += !full
        end
        @test 50 < nfalse < 550          # both answers are exercised
    end

    @testset "a ghost anywhere is a ghost on an axis line; an offset holds likewise" begin
        rng = MersenneTwister(7)
        for trial in 1:300
            n = rand(rng, 2:5, 2)
            box = (1:n[1], 1:n[2])
            g = [rand(rng, n[d]) .< 0.15 for d in 1:2]        # out of bounds, by one index
            h = [rand(rng) < 0.6 ? collect(1:n[d]) : rand(rng, 1:3, n[d]) for d in 1:2]
            # "no cell is a ghost and the slot is at offset Δ from the output slot"
            pred(l) = !(g[1][l[1]] || g[2][l[2]]) &&
                (h[1][l[1]] + 10 * h[2][l[2]]) - (l[1] + 10 * l[2]) == 0
            @test _BA._holds_on_axes(pred, box, 2, [1, 1]) == _BA._holds_on_box(pred, box, 2)
        end
    end

    @testset "not separable: the axis lines can agree where a cell does not" begin
        # lin(l) = l1 * l2 on 1:3 x 1:3, map taken at (1, 1): equal on both axis
        # lines, 4 against 3 at (2, 2).
        lin(l) = l[1] * l[2]
        pred(l) = 1 + (l[1] - 1) + (l[2] - 1) == lin(l)
        @test _BA._holds_on_axes(pred, (1:3, 1:3), 2, [1, 1])
        @test !_BA._holds_on_box(pred, (1:3, 1:3), 2)
    end

    @testset "which subscripts are separable" begin
        names = ["j", "k"]
        function one(e)
            acc = String[]
            return _BA._idx_loop_names!(acc, e, names) && length(acc) <= 1
        end
        @test one(_i(3))
        @test one(_v("j"))
        @test one(_op("max", _op("-", _v("k"), _i(1)), _i(1)))        # a clamp
        @test one(_idx("tbl", _v("j")))                                # a table gather
        @test one(_op("+", _v("k"), _op("*", _i(2), _v("k"))))
        @test one(_op("+", _v("k"), _v("other")))                      # not a loop index
        @test !one(_op("+", _v("j"), _v("k")))
        @test !one(_idx("tbl2", _v("j"), _v("k")))
        @test !one(_op("max", _v("j"), _idx("tbl", _v("k"))))
        # a node with bound variables of its own is not read
        agg = EarthSciAST.OpExpr(
            "faq", EarthSciAST.ASTExpr[]; output_idx = Any["m"],
            expr_body = _v("m"), ranges = Dict("m" => [1, 2])
        )
        @test !one(agg)
        @test !one(_op("+", _v("j"), agg))
    end

    @testset "LANE_CONST lowering is the same in every mode" begin
        W = Float64[10 * a + b for a in 1:6, b in 1:5]
        clampj = _op("max", _op("-", _v("j"), _i(1)), _i(1))
        tables = Dict{String, Any}(
            "ok" => Float64[1, 2, 3, 4, 5, 6],          # affine: the map holds
            "bump" => Float64[1, 2, 5, 4, 5, 6],        # corners and first step agree, j = 3 does not
        )
        cases = [
            # the clamp is inactive on 2:6: the map holds over the box
            ("clamp, inactive", (clampj, _v("k")), (2:6, 1:5)),
            # a table that is affine: holds
            ("table, affine", (_idx("ok", _v("j")), _v("k")), (1:6, 1:5)),
            # a table that deviates in the interior only: must NOT be taken as affine
            ("table, interior bump", (_idx("bump", _v("j")), _v("k")), (1:6, 1:5)),
            # both subscripts through one index each
            ("two separable subscripts", (_idx("ok", _v("j")), _op("min", _v("k"), _i(5))), (1:6, 1:5)),
        ]
        for (label, subs, box) in cases
            before = _BA._BOX_AXES_CHECKS[]
            r = _ba_modes(() -> _ba_shape(_ba_lane(W, subs, box; tables = tables)))
            @test r["1"] == r["0"] == r["verify"]
            @test _BA._BOX_AXES_CHECKS[] > before          # the axis lines answered
            if label == "table, interior bump"
                # W[5, k] at j = 3 is not W[3, k]: whatever the lowering is, it reads the bump
                @test r["1"][1] === :acc
            end
        end
    end

    @testset "a two-index table subscript is never checked on the axis lines" begin
        # t2[j, k] = 1 everywhere but 2 at (2, 2): all strides 0, every corner and
        # both axis lines through (1, 1) agree. Taken as affine the lane would fold
        # to the literal W[1]; the cell (2, 2) reads W[2].
        W = Float64[7.0, 9.0]
        t2 = ones(3, 3); t2[2, 2] = 2.0
        tables = Dict{String, Any}("t2" => t2)
        rec = _BA._LaneRecipe(
            _BA.LANE_CONST, "W", EarthSciAST.ASTExpr[_idx("t2", _v("j"), _v("k"))],
            Int[], Int[], W, ""
        )
        @test !_BA._separable_idx_args(rec, ["j", "k"])
        box = (1:3, 1:3)
        before = _BA._BOX_AXES_CHECKS[]
        r = _BA._derive_lane_repl(
            rec, ["j", "k"], Int[1, 1], _BA._box_corners(box), Bool[false, false],
            0, 0, Int[1, 1], 2, Dict{String, Int}(), tables,
            IdDict{Any, Vector{Float64}}(), box
        )
        @test _BA._BOX_AXES_CHECKS[] == before
        @test !(r isa _BA._LitRepl)
    end

    @testset "end to end: forcing read through clamped and table subscripts" begin
        # D(u[i, k]) = F[i, max(k - 1, 1)] + 2 F[perm[i], min(k + 1, K)] - u[i, k]
        N, K = 6, 5
        perm = Float64[3, 1, 2, 6, 4, 5]
        function model()
            vars = Dict("u" => _BA.ModelVariable(_BA.UnknownVariable; shape = ["i", "k"]))
            body = _op(
                "+",
                _idx("F", _v("i"), _op("max", _op("-", _v("k"), _i(1)), _i(1))),
                _op("*", _n(2.0), _idx("F", _idx("perm", _v("i")), _op("min", _op("+", _v("k"), _i(1)), _i(K)))),
                _op("*", _n(-1.0), _idx("u", _v("i"), _v("k")))
            )
            faq(e) = EarthSciAST.OpExpr(
                "faq", EarthSciAST.ASTExpr[]; output_idx = Any["i", "k"],
                expr_body = e, ranges = Dict("i" => [1, N], "k" => [1, K])
            )
            return _BA.Model(vars, [_BA.Equation(faq(_Didx("u", _v("i"), _v("k"))), faq(body))])
        end
        ics = Dict("u[$i,$k]" => 0.1 * i - 0.05 * k for i in 1:N, k in 1:K)
        function build(compiler, mode, buf)
            return withenv("ESS_BOX_CHECK_AXES" => mode) do
                f!, u0, p, _t, _vm, _diag = _BA._build_evaluator_impl(
                    model(); initial_conditions = ics, param_arrays = Dict("F" => buf),
                    const_arrays = Dict("perm" => perm), compiler = compiler
                )
                (f!, u0, p)
            end
        end
        rhs(b) = (du = zero(b[2]); b[1](du, b[2], b[3], 0.0); du)
        buf = Float64[sin(0.7 * i) + 0.3 * k for i in 1:N, k in 1:K]
        ref = build(:interpreter, "0", buf)
        runs = [build(:native, mode, buf) for mode in ("1", "0", "verify")]
        want = rhs(ref)
        for b in runs
            @test rhs(b) == want
        end
        buf .= Float64[cos(0.4 * i * k) - 0.2 * i for i in 1:N, k in 1:K]      # refresh in place
        want2 = rhs(ref)
        @test want2 != want
        for b in runs
            @test rhs(b) == want2
        end
    end
end
