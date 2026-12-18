# Run the selected manuscript figures, or all nine with the paper settings.
using MashBR.PaperWorkflow: main

if abspath(PROGRAM_FILE) == @__FILE__
    exit(something(main(ARGS), 0))
end
