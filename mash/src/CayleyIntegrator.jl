module EventIntegrator

using ..MASH
import ..MASH: refresh!, hemisphere, ad_to_diab, diab_to_ad

export EventStepper, event_step!, smooth_step!, HarmonicSplit

"""Cayley-propagated diagonal harmonic part. Zero frequencies denote free drift.
Only these spring forces are removed from the full model gradient.
"""
struct HarmonicSplit
    omega::Vector{Float64}
    mass::Vector{Float64}
end

"Allocate (cc,qp,pq) factors for q'=cc*q+qp*p, p'=cc*p-pq*q at native dt."
function flow(split::HarmonicSplit, dt)
    n=length(split.omega)
    cc=Vector{Float64}(undef, n)
    qp=similar(cc)
    pq=similar(cc)
    flow!((cc, qp, pq), split, dt)
end

"Fill and return existing Cayley coefficient vectors without changing split."
function flow!(coeff, split::HarmonicSplit, dt)
    cc, qp, pq=coeff
    n=length(split.omega)
    @inbounds for j = 1:n
        mass=split.mass[j]
        w2=split.omega[j]^2
        x=w2*dt^2/4.0
        denom=1.0+x
        cc[j]=(1.0-x)/denom
        qp[j]=(dt/mass)/denom
        pq[j]=mass*w2*dt/denom
    end
    cc, qp, pq
end

"""Rotate a diabatic spin for half of the supplied native interval dt.

The Bloch angular frequency is 2*sqrt(k^2+d^2), so this half-step uses the
angle sqrt(k^2+d^2)*dt. The two half-steps surround the nuclear update.
"""
@inline function electronic_half(s, k, d, dt)
    r=hypot(k, d)
    # A vanishing electronic Hamiltonian leaves the spin unchanged.
    r==0 && return s
    nx=d/r
    nz=k/r
    sn, cs=sincos(r*dt)
    dp=nx*s[1]+nz*s[3]
    (cs*s[1]-sn*nz*s[2]+(1-cs)*nx*dp, cs*s[2]+sn*(nz*s[1]-nx*s[3]), cs*s[3]+sn*nx*s[2]+(1-cs)*nz*dp)
end

"""Model hook for a fixed-active-surface trial step at native interval dt.
The model supplies force evaluation and the allocation-free nuclear update.
The event solver below handles crossing detection and momentum rescaling.
"""
function smooth_step! end

"""Per-trajectory trial buffers and cached full-step Cayley coefficients.

q0/p0 are overwritten before each trial. Rejected trials restore these values.
Each parallel worker owns its own stepper, never shared mutable buffers.
"""
mutable struct EventStepper
    split::HarmonicSplit
    dt::Float64
    coeff::Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}
    trial_coeff::Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}
    q0::Vector{Float64}
    p0::Vector{Float64}
end

function EventStepper(model, dt)
    split=HarmonicSplit(model.omega, model.mass)
    EventStepper(
        split,
        dt,
        flow(split, dt),
        flow(split, dt),
        zeros(length(model.omega)),
        zeros(length(model.omega)),
    )
end

"Restore q/p and the saved spin/Hamiltonian tuple after a rejected trial."
@inline function restore!(traj, stepper, state)
    copyto!(traj.q, stepper.q0)
    copyto!(traj.p, stepper.p0)
    traj.spin, traj.diabatic_half_gap, traj.diabatic_coupling, traj.adiabatic_half_gap=state
end

"""Locate detected Sz=0 crossings by safeguarded secant and bisection refinement.

traj and stepper are mutated. The model is read-only. dt is in hbar/eV and depth is the
local refinement level. Resolve hops and propagate the remaining interval,
returning the event count for recursive bookkeeping.
Endpoint sign detection still requires timestep convergence to exclude two
unresolved crossings. Root tolerance is 2e-12 times max(1,abs(dt)).
"""
function event_segment!(traj, model, stepper, dt, depth)
    # Bound local subdivision near grazing or clustered surface crossings.
    depth<=30 || error("Crossing refinement exhausted; reduce the nominal timestep")
    remaining=dt
    events=0
    # Discard only a residual time interval smaller than the event solver can resolve.
    while abs(remaining)>2e-14*max(1.0, abs(dt))
        active=hemisphere(traj.spin[3])
        copyto!(stepper.q0, traj.q)
        copyto!(stepper.p0, traj.p)
        state=(traj.spin, traj.diabatic_half_gap, traj.diabatic_coupling, traj.adiabatic_half_gap)
        # Propagate on the incoming surface and bracket a hop if the endpoint changes hemisphere.
        coeff=remaining==stepper.dt ? stepper.coeff :
              flow!(stepper.trial_coeff, stepper.split, remaining)
        smooth_step!(traj, model, remaining, active, coeff)
        hemisphere(traj.spin[3])==active && break
        lo=0.0
        hi=1.0
        flo=active*state[1][3]
        fhi=active*traj.spin[3]
        fraction=0.0
        # Restart each estimate of the crossing time from the same incoming trajectory.
        for iteration = 1:60
            # Alternate safeguarded secant steps with bisection when a grazing crossing pins an
            # endpoint.
            fraction=iteration%4==0 ? (lo+hi)/2 :
                     clamp((lo*fhi-hi*flo)/(fhi-flo), lo+0.05*(hi-lo), hi-0.05*(hi-lo))
            restore!(traj, stepper, state)
            h=remaining*fraction
            smooth_step!(traj, model, h, active, flow!(stepper.trial_coeff, stepper.split, h))
            f=active*traj.spin[3]
            # Accept the hop time when the spin component reaches zero or its time bracket reaches
            # resolution.
            if abs(f)<2e-13 || abs(remaining)*(hi-lo)<2e-12*max(1.0, abs(dt))
                break
            end
            if f>0
                lo=fraction
                flo=f
            else
                hi=fraction
                fhi=f
            end
            # An unconverged root cannot supply a momentum rescaling point.
            iteration==60 && error("Hop root failed to converge")
        end
        refresh!(traj, model)
        pd=0.0
        @inbounds @simd for j in eachindex(traj.p)
            pd+=traj.p[j]*traj.nac[j]/model.mass[j]
        end
        # At Sz=0 check the outgoing direction from dSz/dt = -2 Sx sum_j p_j d_j/m_j. Refine the
        # interval before rescaling if the candidate is incoming or crossings cluster.
        slope=-2traj.spin[1]*pd
        if active*sign(remaining)*slope>=0 || events>=64
            restore!(traj, stepper, state)
            half=remaining/2
            first=event_segment!(traj, model, stepper, half, depth+1)
            second=event_segment!(traj, model, stepper, remaining-half, depth+1)
            return events+first+second
        end
        allowed=rescale!(traj.p, traj.nac, model.mass, -2active*traj.adiabatic_half_gap)
        events+=1
        # Set the sign at the root to the outgoing side within floating-point precision.
        nextactive=allowed ? -active : active
        sx, sy, sz=traj.spin
        xy=hypot(sx, sy)
        z=nextactive*2e-13
        traj.spin=(sx/xy*sqrt(1-z*z), sy/xy*sqrt(1-z*z), z)
        remaining*=1-fraction
    end
    events
end

"Advance traj through one nominal interval, including resolved hops, and return nothing."
function event_step!(traj, model, stepper::EventStepper, dt = stepper.dt)
    event_segment!(traj, model, stepper, dt, 0)
    nothing
end

end
