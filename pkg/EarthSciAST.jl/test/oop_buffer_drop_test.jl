# ESS_OOP_BUFFER_DROP (tree_walk/oop.jl, `_forcing_buffer_container`).
#
# The out-of-place build product and the `inspect` sink publish every live
# forcing buffer a build registered, raw `param_arrays` entries and
# DiscreteMaterializer caches alike, and a compiled backend takes each of them
# as a program argument. The switch leaves the buffers whose name matches a
# regular expression out of that container (a component evaluated wholly in the
# discrete cache registers thousands of intermediate caches no compiled program
# reads). This pins:
#   * unset, every buffer is published, name-sorted, aliased;
#   * set, the matching names are gone from the container AND from the index,
#     the positions of the rest are contiguous, and the kept views are still the
#     aliased host buffers;
#   * `pgather` itself is not modified (host fills still see every cache).
using Test
using EarthSciAST

@testset "ESS_OOP_BUFFER_DROP: named buffers left out of the published container" begin
    ESM = EarthSciAST
    pg = Dict{String, ESM._PGatherArray}(
        "Col.out_1" => ESM._PGatherArray([1.0, 2.0], [2], true),
        "Col.tmp_a" => ESM._PGatherArray([3.0], [1], true),
        "Col.tmp_b" => ESM._PGatherArray([4.0], [1], true),
        "Met.T" => ESM._PGatherArray([5.0, 6.0, 7.0], [3]),
    )
    all_names = (Symbol("Col.out_1"), Symbol("Col.tmp_a"), Symbol("Col.tmp_b"), Symbol("Met.T"))

    bufs, idx = withenv("ESS_OOP_BUFFER_DROP" => nothing) do
        ESM._forcing_buffer_container(pg)
    end
    @test keys(bufs) == all_names
    @test idx == Dict("Col.out_1" => 1, "Col.tmp_a" => 2, "Col.tmp_b" => 3, "Met.T" => 4)
    @test bufs[Symbol("Met.T")] === pg["Met.T"].flat

    bufs, idx = withenv("ESS_OOP_BUFFER_DROP" => "") do
        ESM._forcing_buffer_container(pg)
    end
    @test keys(bufs) == all_names

    bufs, idx = withenv("ESS_OOP_BUFFER_DROP" => raw"^Col\.(?!out_)") do
        ESM._forcing_buffer_container(pg)
    end
    @test keys(bufs) == (Symbol("Col.out_1"), Symbol("Met.T"))
    @test idx == Dict("Col.out_1" => 1, "Met.T" => 2)
    @test bufs[Symbol("Col.out_1")] === pg["Col.out_1"].flat
    @test bufs[Symbol("Met.T")] === pg["Met.T"].flat
    @test length(pg) == 4                      # the build's own registry is untouched
end
