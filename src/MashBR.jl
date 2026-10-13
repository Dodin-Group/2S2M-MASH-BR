"""Numerical implementation and dependency planning for the 2S2M study."""
module MashBR

# Include each module once. Stage scripts share these precompiled definitions.
include("../settings.jl")
include("../TwoStateTwoMode.jl")
include("../bath.jl")
include("../launch.jl")
include("../readout/Readout.jl")
include("../workflow.jl")

end
