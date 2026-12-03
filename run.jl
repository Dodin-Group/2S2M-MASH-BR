# Run the selected manuscript figures, or all seven with the paper settings.
using MashBR: PaperWorkflow
using .PaperWorkflow

if abspath(PROGRAM_FILE) == @__FILE__
    exit(something(main(ARGS), 0))
end
