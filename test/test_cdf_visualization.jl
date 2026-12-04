# julia --project=. --startup-file=no test/test_cdf_visualization.jl
module CDFVisualizationTest

using Random, Test, Compose
using Distributions: Beta, Dirichlet, cdf, ccdf
import Cairo, Fontconfig

include(joinpath(@__DIR__, "..", "src", "adaptive", "cdf_uncertainty.jl"))
using .CDFUncertainty: BetaCDFRegion

# Reuse the supplied-parameter HDR layout helpers. Its experiment does not run.
include("test_hdr_visualization.jl")
const HDR = HDRVisualizationTest
using .HDRVisualizationTest: label, poly, path, dot, ternary_xy, GREEN, INK, ORANGE

# Match the counts and group order in test/output/hdr/hdr_simplex_2-3-2-4.png.
const INPUT_COUNTS = [2, 3, 2]
const OUTPUT_DIR = joinpath(@__DIR__, "output", "cdf")
const SIMPLEX_SIDE = 485

"""Intersect pairs of active bounds with the simplex and order the vertices."""
function region_vertices(lower, upper)
    vertices = NTuple{3,Float64}[]
    tolerance = 8eps(Float64)
    for free in 1:3
        i, j = mod1(free+1, 3), mod1(free+2, 3)
        for x in (lower[i], upper[i]), y in (lower[j], upper[j])
            remaining = 1 - x - y
            lower[free] - tolerance <= remaining <= upper[free] + tolerance || continue
            remaining = clamp(remaining, lower[free], upper[free])
            point = ntuple(k -> k == i ? x : k == j ? y : remaining, 3)
            any(v -> all(abs(a-b) <= tolerance for (a,b) in zip(v, point)), vertices) ||
                push!(vertices, point)
        end
    end
    length(vertices) >= 3 || error("the CDF region is too small to draw as a polygon")
    center2 = sum(p -> p[2], vertices) / length(vertices)
    center3 = sum(p -> p[3], vertices) / length(vertices)
    return sort!(vertices; by=p -> atan(p[3]-center3, p[2]-center2))
end

function make_experiment(input_counts, epsilon)
    length(input_counts) >= 3 || throw(ArgumentError("a ternary plot requires at least three parameters"))
    region = BetaCDFRegion(input_counts; epsilon)
    parameters = region.phi
    groups = length(parameters) == 3 ? [[1], [2], [3]] : HDR.balanced_groups(parameters)
    # A group sum can take every value between the sums of its lower and upper
    # bounds. Disjoint groups share only the original sum-to-one constraint.
    lower = HDR.group_probabilities(region.lower, groups)
    upper = HDR.group_probabilities(region.upper, groups)
    vertices = region_vertices(lower, upper)
    draws = rand(MersenneTwister(HDR.SEED+1), Dirichlet(parameters), HDR.VALIDATION_SAMPLES)
    inside = [p in region for p in eachcol(draws)]
    grouped = [HDR.group_probabilities(p, groups) for p in eachcol(draws)]
    projected = [within_bounds(p, lower, upper) for p in grouped]
    coverage = count(inside) / length(inside)
    projected_coverage = count(projected) / length(projected)
    return (; region, parameters, groups, lower, upper, vertices, inside, grouped, projected,
             coverage, projected_coverage)
end

within_bounds(p, lower, upper) = all(lo <= x <= hi for (x, lo, hi) in zip(p, lower, upper))

function run_checks(e)
    region = e.region
    @testset "Marginal Beta CDF credible region" begin
        q = region.epsilon / (2length(region.phi))
        for (i, a) in enumerate(region.phi)
            marginal = Beta(a, sum(region.phi) - a)
            @test cdf(marginal, region.lower[i]) ≈ q
            @test ccdf(marginal, region.upper[i]) ≈ q
        end
        @test all(p -> sum(p) ≈ 1 && within_bounds(p, e.lower, e.upper), e.vertices)
        @test all(p -> count(i -> p[i] ≈ e.lower[i] || p[i] ≈ e.upper[i], 1:3) >= 2, e.vertices)
        @test all(e.projected .| .!e.inside)
        if length(e.parameters) == 3
            @test e.inside == e.projected
        elseif e.parameters == [2, 3, 2, 4]
            @test e.groups == [[4], [2], [1, 3]]
            @test e.lower ≈ [region.lower[4], region.lower[2], region.lower[1]+region.lower[3]]
            @test e.upper ≈ [region.upper[4], region.upper[2], region.upper[1]+region.upper[3]]
        end
        @test !(region.lower in region)
        vertex = zeros(length(e.parameters))
        vertex[1] = 1.0
        @test !(vertex in region)
        vertex[1] = NaN
        @test !(vertex in region)
        @test !([1.0] in region)
        @test [1.0] in BetaCDFRegion([2]; epsilon=0.05)
        uniform = BetaCDFRegion([1, 1]; epsilon=0.05)
        @test uniform.lower ≈ fill(0.0125, 2)
        @test uniform.upper ≈ fill(0.9875, 2)
        @test length(BetaCDFRegion(fill(2, 14); epsilon=0.05).lower) == 14
        @test_throws ArgumentError BetaCDFRegion(Float64[]; epsilon=0.05)
        @test_throws ArgumentError BetaCDFRegion([2, 0, 2]; epsilon=0.05)
        @test_throws ArgumentError BetaCDFRegion([2, 3, 2]; epsilon=1.0)
        # The theoretical guarantee is joint posterior mass. Allow sampling error
        # when checking it against the independent validation draws.
        margin = 4sqrt(region.epsilon * (1-region.epsilon) / HDR.VALIDATION_SAMPLES)
        @test e.coverage >= 1 - region.epsilon - margin
    end
end

function add_simplex!(elements, e; left, baseline)
    side = SIMPLEX_SIDE
    center = left + side / 2
    xy(p) = ternary_xy(p, left, baseline, side)
    corners = ((1.0,0.0,0.0), (0.0,1.0,0.0), (0.0,0.0,1.0))
    push!(elements, poly(collect(xy.(corners)); color="#f6faf7", edge="#9eafa3", width=1.2))
    outline = xy.(e.vertices)
    push!(elements, poly(outline))
    for t in 0.2:0.2:0.8
        for g in 1:3
            i, j = mod1(g+1, 3), mod1(g+2, 3)
            a = ntuple(k -> k == g ? t : k == i ? 1-t : 0.0, 3)
            b = ntuple(k -> k == g ? t : k == j ? 1-t : 0.0, 3)
            push!(elements, path([xy(a), xy(b)]; color="#b5c9b9", width=0.65))
        end
        tick = string(round(t; digits=1))
        x1,y1 = xy((t,0,1-t))
        x3,y3 = xy((0,1-t,t))
        push!(elements, label(left+side*t, baseline+19, tick; size=8, align=hcenter))
        push!(elements, label(x1-12, y1, tick; size=8, align=hright))
        push!(elements, label(x3+12, y3, tick; size=8))
    end
    for i in 1:min(HDR.PLOT_SAMPLES, length(e.inside))
        x,y = xy(e.grouped[i])
        push!(elements, dot(x, y; color=e.inside[i] ? INK : ORANGE,
                            radius=e.inside[i] ? 2.3 : 3.8, hollow=!e.inside[i]))
    end
    push!(elements, path(vcat(outline, outline[1:1]); color="#0d1e15", width=2.4))
    positions = ((left,baseline+50), (left+side,baseline+50), (center,xy(corners[3])[2]-22))
    for (i, (x,y)) in enumerate(positions)
        push!(elements, label(x, y, "<i>q</i><sub>$i</sub>"; size=12, align=hcenter))
    end
end

function add_parameter_summary!(elements, e)
    push!(elements, label(45, 156, "Supplied Dirichlet parameters"; size=14))
    for i in 1:min(12, length(e.parameters))
        push!(elements, label(45, 200+25(i-1), "phi[$i] = $(e.parameters[i])"; size=12))
    end
    if length(e.parameters) > 12
        push!(elements, label(45, 506, "First 12 parameters shown"; size=10))
    end
    push!(elements, label(45, 535, "Dimension: $(length(e.parameters))"; size=12))
    push!(elements, label(45, 563, "Parameter sum: $(sum(e.parameters))"; size=12))
    push!(elements, label(45, 605, "USER-SUPPLIED INPUT"; size=11, color="#92501e"))
    push!(elements, label(45, 634, "Parameters read directly from the list."; size=10))
    push!(elements, label(45, 657, "Beta bounds apply to the original probabilities."; size=10))
    push!(elements, label(45, 680, "Grouping is for visualization only."; size=10))
    push!(elements, label(45, 764,
        "Group totals: $(join(HDR.group_probabilities(e.parameters, e.groups), ", "))"; size=11))
end

function make_figure(e)
    width, height = HDR.FIGURE_WIDTH, HDR.figure_height(e)
    region = e.region
    projected = length(e.parameters) > 3
    elements = Any[poly([(0,0),(width,0),(width,height),(0,height)]; color="white")]
    title = projected ? "Given Dirichlet parameters: projected CDF region" :
                        "Given Dirichlet parameters: direct CDF region"
    push!(elements, label(45, 44, title; size=22))
    push!(elements, label(45, 82,
        "Marginal Beta quantiles | epsilon = $(region.epsilon) | validation seed = $(HDR.SEED+1)"; size=12))
    add_parameter_summary!(elements, e)
    simplex_title = length(e.parameters) <= 6 ? "Dirichlet($(join(e.parameters, ", ")))" :
                                              "Dirichlet with $(length(e.parameters)) parameters"
    push!(elements, label(802.5, 156, simplex_title; size=15, align=hcenter))
    add_simplex!(elements, e; left=560.0, baseline=670.0)
    q = round(region.epsilon / (2length(e.parameters)); sigdigits=4)
    measured = round(100e.coverage; digits=2)
    push!(elements, label(802.5, 761, "Per-tail probability q = $q"; size=10, align=hcenter))
    push!(elements, label(802.5, 787, "Full CDF coverage: $measured%";
                          size=10, align=hcenter))
    if projected
        projected_coverage = round(100e.projected_coverage; digits=2)
        push!(elements, label(802.5, 813, "Projected coverage: $projected_coverage%";
                              size=10, align=hcenter))
    end
    push!(elements, poly([(45,881),(65,881),(65,897),(45,897)]; color=GREEN, edge=INK))
    push!(elements, label(76, 890, projected ? "Projected CDF credible region" : "CDF credible region"; size=10))
    push!(elements, path([(440,890),(471,890)]; width=2.4))
    push!(elements, label(482, 890, "Boundary from the Beta bounds"; size=10))
    push!(elements, dot(53,923))
    push!(elements, label(68, 923, "Inside original CDF set"; size=10))
    push!(elements, dot(447,923; color=ORANGE, radius=3.8, hollow=true))
    push!(elements, label(462, 923, "Outside original CDF set"; size=10))
    note = projected ? "An orange point can lie inside the shading because grouping hides individual probabilities." :
                       "The shading and point colors use the same bounds on all three probabilities."
    push!(elements, label(45, 964, note; size=11))
    group_text = join(["q$i = " * join("θ" .* string.(g), " + ") for (i,g) in enumerate(e.groups)], "     |     ")
    if length(group_text) > 96
        group_text = "Group membership is listed in the console output."
    end
    push!(elements, label(45, 995, group_text; size=11))
    push!(elements, label(45, 1024, "Original probability bounds"; size=10))
    for i in 1:min(10, length(e.parameters))
        lo, hi = round(region.lower[i]; digits=4), round(region.upper[i]; digits=4)
        x = isodd(i) ? 45 : 635
        push!(elements, label(x, 1054+23fld(i-1, 2), "θ$i ∈ [$lo, $hi]"; size=10))
    end
    return HDR.assemble_figure(elements, width, height), width, height
end

function make_simplex_figure(e)
    left, top, bottom = 60, 50, 70
    baseline = top + SIMPLEX_SIDE * sqrt(3) / 2
    width = SIMPLEX_SIDE + 2left
    height = ceil(Int, baseline + bottom)
    elements = Any[poly([(0,0),(width,0),(width,height),(0,height)]; color="white")]
    add_simplex!(elements, e; left, baseline)
    return HDR.assemble_figure(elements, width, height), width, height
end

function main(; input_counts=INPUT_COUNTS, epsilon=HDR.EPSILON, output_dir=OUTPUT_DIR)
    experiment = make_experiment(input_counts, epsilon)
    run_checks(experiment)
    figure, width, height = make_figure(experiment)
    mkpath(output_dir)
    draw(SVG(joinpath(output_dir, "cdf_simplex.svg"), width*px, height*px), figure)
    draw(PNG(joinpath(output_dir, "cdf_simplex.png"), width*px, height*px; dpi=120), figure)
    simplex, simplex_width, simplex_height = make_simplex_figure(experiment)
    draw(PNG(joinpath(output_dir, "cdf_simplex_only.png"), simplex_width*px, simplex_height*px; dpi=600), simplex)
    println("CDF bounds: ", collect(zip(experiment.region.lower, experiment.region.upper)))
    println("Plot groups: ", experiment.groups)
    println("Held-out full CDF coverage: ", experiment.coverage)
    println("Held-out projected coverage: ", experiment.projected_coverage)
    println("Saved cdf_simplex.png, cdf_simplex.svg, and cdf_simplex_only.png to ", output_dir)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    CDFVisualizationTest.main()
end
