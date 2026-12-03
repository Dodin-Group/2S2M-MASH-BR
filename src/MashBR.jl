"""Numerical implementation and dependency planning for the 2S2M study."""
module MashBR

# Load the same physics modules for individual figures and the combined paper run.
include("../settings.jl")
include("../TwoStateTwoMode.jl")
include("../bath.jl")
include("../launch.jl")
include("../readout/Readout.jl")
include("../workflow.jl")

end
