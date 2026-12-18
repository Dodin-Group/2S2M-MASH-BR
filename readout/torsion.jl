# Both views trace over the two diabatic sheets. Figures 4 and 8 use the full state at the second CI.
wigner_modes(kind) = (
    tuning = get(ENV, "MASH_BR_WIGNER_" * uppercase(string(kind)), "0") == "1",
    torsion = get(ENV, "MASH_BR_TORSION_" * uppercase(string(kind)), "0") == "1",
)

"""Set up the requested slices at the CI and at x = 0. Only radiative torsion excludes g."""
function wigner_readout(x, phi, V, config, kind, times, modes)
    data = Dict{String,Any}("wigner_times_fs"=>times)
    sheets = angular = keep = nothing
    if modes.tuning
        sheets = ci_vectors(x, phi, V, config.model)
        data["wigner_kernel"] = zeros(ComplexF64,length(x),length(x),length(times))
    end
    if modes.torsion
        kind == :rad && (keep = setdiff(axes(V,2), [config.radiation.ground_index]))
        # Evaluate the tuning DVR basis at x = 0 on both sides to integrate out p_x.
        dx = x[2]-x[1]
        weights = sinc.(-x ./ dx) ./ sqrt(dx)
        v = reshape(V, length(phi),length(x),2,:)
        cols = isnothing(keep) ? axes(V,2) : keep
        angular = [dropdims(sum(v[:,:,a,cols] .* weights'; dims=2); dims=2) for a in 1:2]
        data["phi_grid"] = phi
        data["torsion_kernel"] = zeros(ComplexF64,length(phi),length(phi),length(times))
    end
    (; sheets, angular, keep, data)
end

function record_torsion!(w, rho, i; launch=nothing)
    # Figure 5 uses the full FC state. For Figure 9, restrict MASH optical gain and the illuminated
    # PSBR and SBR operators to the excited block. ci_kernel normalises each by its trace.
    # The radial contraction used for Figure 10 distances does not enter the Wigner plots.
    w.data["torsion_kernel"][:,:,i] = isnothing(w.keep) ?
        ci_kernel(w.angular, rho; launch) : ci_kernel(w.angular, rho[w.keep,w.keep])
end

# Berry (1977), Sec. 7, Eq. (7.4), hbar=1, extended linearly to a density matrix.
# Integrating exp(i*d*X) from -pi/2 to pi/2 and dividing by pi, for integer d.
function fourier_weight(d)
    d == 0 && return 1.0
    iseven(d) && return 0.0
    return (mod(d,4) == 1 ? 2.0 : -2.0)/(pi*d)
end

"""Angular Wigner transform at integer p_phi (ħ = 1). Split the even grid's Nyquist cosine equally."""
function torsional_wigner(phi, kernels)
    n = length(phi)
    modes = -(n÷2):(n÷2)
    angles = collect(-90:0.5:269.5)
    T = cis.(-modes * phi') / sqrt(n)
    T[[1,end],:] ./= 2
    # Evaluate the integral directly at integer momenta, then sum exp(i(m-l)φ) by FFT.
    weights = [fourier_weight(s-2k) for k in modes, s in -n:n]
    phase = cis.(deg2rad(first(angles)) .* (-n:n)) / (2pi)
    F = zeros(ComplexF64,length(angles),2n+1)
    field = zeros(length(modes),length(angles),size(kernels,3))
    for (t,K) in enumerate(eachslice(kernels; dims=3))
        R = T * K * T'
        for (j,l) in enumerate(modes), (i,m) in enumerate(modes)
            F[mod(m-l,length(angles))+1,m+l+n+1] = R[i,j] * phase[m-l+n+1]
        end
        field[:,:,t] = weights * transpose(real.(bfft(F,1)))
    end
    angles, collect(modes), field
end
