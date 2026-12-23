# Uses the document fixtures from recurrence_group_discrete_test.jl.
using ForwardDiff

function _tile_solve(n, m, src, width; variant = :base)
    doc = _rg_doc(n, m, guard = variant == :guard)
    eqs = doc["models"]["M"]["equations"]
    if variant == :neighbor
        # Reading a different lane of the surface cache forces a fallback.
        x = only(e for e in eqs if e["lhs"] == "x")
        x["rhs"]["expr"]["args"][2] = _rg_idx("rr", n, _rg_o("-", m + 1, "w"))
    elseif variant == :external
        # An additional consumer needs the complete intermediate at every step.
        rhs = last(eqs)["rhs"]
        rhs["expr"] = _rg_o("+", rhs["expr"], _rg_idx("rr", 1, "w"))
    end
    return withenv(
        "ESS_DISCRETE_TILE_WIDTH" => string(width),
        "ESS_DISCRETE_TILE_AXIS" => "w",
        "ESS_DISCRETE_TILE_OUTPUT" => "x",
        "ESS_RECURRENCE_GROUP_FUSE" => "1",
        "ESS_RECURRENCE_GROUP_TEMPORARIES" => "1"
    ) do
        dm = _RG.DiscreteMaterializer()
        ics = Dict{String, Float64}("u[$w]" => 1.0 for w in 1:m)
        f!, u0, p, _, _ = _RG._build_evaluator(
            _RG.load_string(JSON3.write(doc));
            compiler = :native, initial_conditions = ics,
            param_arrays = Dict("src" => src), materialize_out = dm
        )
        return (; dm, f!, u0, p)
    end
end

function _tile_rhs(a, u)
    du = similar(u)
    a.f!(du, u, a.p, 0.0)
    return du
end

@testset "discrete materialization over independent lanes" begin
    n, m = 9, 7
    for variant in (:base, :guard, :neighbor, :external), width in (1, 3, 7, 10)
        src = collect(1.0:m)
        variant == :guard && (src[3] = 20.0)
        plain = _tile_solve(n, m, src, 0; variant)
        trial = _tile_solve(n, m, src, width; variant)
        tiled = width < m && variant != :neighbor
        @test haskey(trial.dm.caches, "cp") == !tiled
        @test haskey(trial.dm.caches, "rr") == (!tiled || variant == :external)
        @test Set(trial.dm.var_order) == Set(keys(trial.dm.caches))
        for pass in 1:2
            if pass == 2
                src .+= 0.19
                src[3] = 0.6
                src[7] = 20.0
                plain.dm.materialize!()
                trial.dm.materialize!()
            end
            for key in keys(trial.dm.caches)
                @test _rg_bits(plain.dm.caches[key]) == _rg_bits(trial.dm.caches[key])
            end
            @test _rg_bits(_tile_rhs(plain, plain.u0)) == _rg_bits(_tile_rhs(trial, trial.u0))
            @test ForwardDiff.jacobian(u -> _tile_rhs(plain, u), plain.u0) ==
                ForwardDiff.jacobian(u -> _tile_rhs(trial, u), trial.u0)
        end
    end
end
