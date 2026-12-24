# The recurrence_group_discrete_test and discrete_tile_test fixtures provide
# two-dimensional FAQ constructors and state Jacobian helpers.
function _packed_case(n, m, src, width, variant)
    doc = _rg_doc(n, m)
    model = doc["models"]["M"]
    vars = model["variables"]
    for key in ("cp", "hm")
        delete!(vars, key)
    end
    rhs = last(model["equations"])
    at(key) = _rg_idx(key, "k", "w")
    mask = _rg_o("+", _rg_idx("src", "w"), _rg_o("*", 0.1, "k"))
    a = _rg_o("+", _rg_idx("src", "w"), _rg_o("*", 0.5, "k"))
    test = _rg_o(">", at("B"), 1.0)
    value = _rg_o("*", at("Hh"), at("Hh"))
    y = _rg_o("ifelse", test, variant == :nonzero ? 3.0 : 0.0, at("den"))
    x = _rg_o("+", at("rr"), variant == :escape ? at("den") : 0.25)
    eq(name, body) = Dict{String, Any}("lhs" => name, "rhs" => _rg_faq2(body))
    model["equations"] = Any[eq("B", mask), eq("Hh", a), eq("den", value), eq("rr", y), eq("x", x), rhs]
    return withenv(
        "ESS_DISCRETE_TILE_WIDTH" => string(width), "ESS_DISCRETE_TILE_AXIS" => "w",
        "ESS_DISCRETE_TILE_OUTPUT" => "x", "ESS_DISCRETE_PACK_INNER" => "k",
        "ESS_DISCRETE_PACK_OUTPUT" => "rr"
    ) do
        dm = _RG.DiscreteMaterializer()
        ics = Dict{String, Float64}("u[$w]" => 1.0 for w in 1:m)
        f!, u0, p, _, _ = _RG._build_evaluator(
            _RG.load_string(JSON3.write(doc)); compiler = :native,
            initial_conditions = ics, param_arrays = Dict("src" => src), materialize_out = dm
        )
        return (; dm, f!, u0, p)
    end
end

@testset "packing independent lanes with a live mask" begin
    n, m = 6, 7
    for w in (1, 3), variant in (:pack, :nonzero, :escape)
        src = zeros(m)
        plain = _packed_case(n, m, src, 0, variant)
        trial = _packed_case(n, m, src, w, variant)
        @test haskey(trial.dm.caches, "rr") == (variant == :pack)
        for values in (zeros(m), ones(m), [0., 1., 0.5, 0.4, 0.7, 1., 0.0],
                       [1., 1., 1., 0.9, 1., 1., 1.], zeros(m))
            src .= values
            plain.dm.materialize!()
            trial.dm.materialize!()
            @test _rg_bits(plain.dm.caches["x"]) == _rg_bits(trial.dm.caches["x"])
            @test _rg_bits(_tile_rhs(plain, plain.u0)) == _rg_bits(_tile_rhs(trial, trial.u0))
            @test ForwardDiff.jacobian(u -> _tile_rhs(plain, u), plain.u0) ==
                ForwardDiff.jacobian(u -> _tile_rhs(trial, u), trial.u0)
        end
    end
end
