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
