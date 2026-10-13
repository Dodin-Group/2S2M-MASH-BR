# One front door for the paper defaults or a customised subset of Figures 1-5.
using MashBR: PaperWorkflow
using .PaperWorkflow

if abspath(PROGRAM_FILE) == @__FILE__
    exit(something(main(ARGS), 0))
end
