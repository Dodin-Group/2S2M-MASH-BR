# Figure S1. Compare the sampled Ohmic continuum with the actual MASH bath.
include("common.jl")

function bath_convergence(settings)
    phonon = settings["phonon"]
    selected = phonon["modes_per_channel"]
    counts = sort!(unique([5, 10, 20, 40, 80, 200, selected]))
    cutoff = phonon["omega_c_x"]
    cap = phonon["maximum_x"] / cutoff
    # Both baths have the same spectrum when scaled by their cutoff frequencies.
    cap ≈ phonon["maximum_phi"] / phonon["omega_c_phi"] ||
        error("S1 requires a common scaled bath cutoff")
    u = collect(range(1e-12, cap; length = 500))
    j = u .* exp.(-u)
    # Use the ratio of midpoint averages of j and u in each interval.
    du = diff(u)
    increments = du .* (j[1:end-1] .+ j[2:end]) ./ (u[1:end-1] .+ u[2:end])
    continuum = [0.0; cumsum(increments)] ./ pi
    curves = zeros(length(u), length(counts))
    errors = zeros(length(counts))
    for (i, n) in enumerate(counts)
        channel = merge(phonon, Dict("modes_per_channel" => n))
        bath = Bath.MolecularBath(merge(settings, Dict("phonon" => channel)))
        modes = bath.omega[3:2+n] ./ cutoff
        curves[:, i] = searchsortedlast.(Ref(modes), u) ./ (n * pi)
        delta = continuum .- curves[:, i]
        errors[i] = dot(du, delta[1:end-1] .+ delta[2:end]) / 2
    end
    return Dict("u" => u, "continuum" => continuum, "counts" => counts,
                "curves" => curves, "errors" => errors, "selected" => [selected])
end

if abspath(PROGRAM_FILE) == @__FILE__
    save_data("s1", bath_convergence(load_settings()))
end
