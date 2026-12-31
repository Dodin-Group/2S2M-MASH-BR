"""Numerical implementation and dependency planning for the 2S2M study."""
module MashBR

# Individual figures and the full paper run share these modules.
include("../settings.jl")
include("../TwoStateTwoMode.jl")
include("../bath.jl")
include("../launch.jl")
include("../readout/Readout.jl")
include("../workflow.jl")

end
