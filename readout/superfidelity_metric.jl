# Evaluate Figure 10 distances on Hermitian, trace-one copies of the operators. Radially contract only
# when the purity exceeds one.
const NUMERICAL_TOLERANCE = 2e-10

"""Return the Hermitian part divided by its real trace, leaving the input unchanged."""
function hermitize_and_normalize(matrix)
    hermitian = (ComplexF64.(matrix) + matrix')/2
    trace = real(tr(hermitian))
    # A vanishing selected trace cannot be scaled to a trace-one operator.
    isfinite(trace) && abs(trace) >= 1e-14 || error("Cannot trace-normalize operator")
    hermitian/trace
end

"""Real Hilbert-Schmidt inner product. Inputs here are Hermitian operators."""
function hs_inner(a, b)
    value = dot(a, b)

    real(value)
end

"""
Apply radial contraction toward the maximally mixed Hermitian, trace-one matrix.
Return a new matrix only when Tr(X^2)>1. Otherwise return the input unchanged.
Also return purity and contraction-factor diagnostics. d is the working block
size: 856 for FC, 855 after removing the optical ground for radiation.
"""
function radial_bn(operator)
    d = size(operator, 1)
    purity = hs_inner(operator, operator)
    minimum = 1/d

    scale = 1.0
    corrected = operator
    corrected_purity = purity
    if purity > 1
        scale = sqrt((1-minimum)/(purity-minimum))
        corrected = scale*operator
        for i = 1:d
            corrected[i, i] += (1-scale)*minimum
        end
        corrected_purity = hs_inner(corrected, corrected)

    end
    corrected,
    Dict("raw_purity"=>purity, "B_N_radial_scale"=>scale, "corrected_purity"=>corrected_purity)
end

"""
Return three pairwise C'=sqrt(1-G) values and their operator/pair diagnostics.
Applies Hermitisation, trace normalisation and radial_bn identically to all inputs.
C' lies in [0,sqrt(2)] on B_N, and in [0,1] for positive density matrices.
The raw input operators are not changed. For radiation, ground_index selects the
optical-ground row and column to exclude before normalising comparison copies.
All inner products use the complete remaining block.
"""
function evaluate_superfidelity_metric(mash, br, sbr; ground_index = nothing)
    if ground_index !== nothing
        n = size(mash, 1)
        # Remove only the configured optical-ground row and column when comparing excited blocks.
        all(a -> size(a) == (n, n), (mash, br, sbr)) ||
            error("Comparison operators must share a square retained basis")
        ground_index isa Integer && 1 <= ground_index <= n && n > 1 ||
            error("Optical-ground index must select one state in the retained basis")
        excited = [i for i = 1:n if i != ground_index]
        mash, br, sbr = (a[excited, excited] for a in (mash, br, sbr))
    end
    method = ground_index === nothing ? "BR" : "PSBR"
    corrected = Dict{String,Matrix{ComplexF64}}()
    operators = Dict{String,Any}()
    for (name, a) in zip(("MASH", method, "SBR"), (mash, br, sbr))
        corrected[name], operators[name] = radial_bn(hermitize_and_normalize(a))
    end
    distances, pairs = Dict{String,Float64}(), Dict{String,Any}()
    for (a, b) in (("MASH", method), ("MASH", "SBR"), (method, "SBR"))
        key = a * "_" * b
        overlap = hs_inner(corrected[a], corrected[b])
        # Roundoff at the Hilbert--Schmidt boundary can leave a tiny negative purity complement before
        # the square root.
        complement = sqrt(
            max(0, 1-operators[a]["corrected_purity"]) * max(0, 1-operators[b]["corrected_purity"]),
        )
        g = overlap+complement
        # Accept only roundoff outside the square-root domain of the distance.
        -1-NUMERICAL_TOLERANCE <= g <= 1+NUMERICAL_TOLERANCE || error("G outside [-1,1]")
        g = clamp(g, -1, 1)
        distances[key] = sqrt(max(0, 1-g))
        pairs[key] =
            Dict("hilbert_schmidt_overlap"=>overlap, "superfidelity"=>g, "distance"=>distances[key])
    end
    distances,
    Dict(
        "definition"=>"C'(A,B)=sqrt(1-G(A,B))",
        "superfidelity"=>"G(A,B)=Tr(AB)+sqrt((1-Tr(A^2))(1-Tr(B^2)))",
        "domain"=>"Hermitian trace-one Hilbert--Schmidt unit ball B_N",
        "optical_ground_index_1based"=>ground_index,
        "operators"=>operators,
        "pairs"=>pairs,
    )
end
