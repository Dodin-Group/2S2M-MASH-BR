# By default, reproduce the seven numerical figures in the main text.
using MashBR.PaperWorkflow: main

if abspath(PROGRAM_FILE) == @__FILE__
    exit(something(main(ARGS), 0))
end
