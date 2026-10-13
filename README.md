# 2S2M MASH-BR

Code for comparing coordinate space wavepacket dynamics for the two-state,
two-mode model of retinal photoisomerisation, obtained through secular and partial-secular
Bloch-Redfield master equation approaches and through the mapping approach to
surface hopping (MASH). The repository reproduces Figures 1-5 of the study:

**Secularisation Distorts Early-Time Wavepacket Structure in Nonadiabatic Dynamics Underlying Retinal Photophysics**

Numerical calculations are written in Julia. Figures use CairoMakie and matplotlib.

## Installation

Requires Julia 1.12, Python 3.10-3.12, and LaTeX with `dvipng` for figure labels.
From this directory:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHON_EXE="$PWD/.venv/bin/python"
```

For Figure 1 or the full paper run, also install its plotting dependencies:

```sh
julia --project=plotters -e 'using Pkg; Pkg.instantiate()'
```

## Requirements and Runtime

The reference run used an 8-core M2 Mac with 24 GB RAM and `--threads 8`,
took about 36 minutes and retained 7.1 GiB of results.
Allow about **46 GiB of free disk** for a full paper run.

## Pipeline at a Glance

The full paper run shares calculations between figures:

```text
TwoStateTwoMode.jl
  |
  +--> 2,578 DVR eigenstates --------------------------> Figure 1
  |      |
  |      `--> 856-state basis
  |             |
  |         bath.jl + launch.jl
  |             `-----------------------> SBR / PSBR ----+
  |                                                      |
  `--> Forces                                            |
         |                                               |
       bath.jl + launch.jl                                |
       (discretised baths)                                |
         `------------------------------> MASH ----------+
                                                         |
                                  Franck-Condon and incoherent radiation results
                                             /                       \
                                            v                         v
                             Coordinate Densities and Yields   Vibronic operators
                                            |                  (MASH: inverse Wigner)
                                            v                         |
                                      Figures 2 and 4                 v
                                                              Operator Comparison
                                                                      |
                                                                      v
                                                                   Figure 5

Operator Increment Check --> OperatorAction.jl -----------> Figure 3
```

MASH propagation does not use the DVR basis. Figure 3 is independent of the
dynamics and uses bundled operator primitives.

## Reproduce the Paper

```sh
julia --project=. run.jl
```

PDFs and PNGs are saved in `output/paper/figures/`.
Completed calculations are reused when their inputs match. Add `--fresh` to rerun.

## Individual Figures

Each figure runs its required calculations automatically.

| Figure | Calculation | Reproduce | Plot Saved Data |
|---|---|---|---|
| 1 | Vibronic eigenstates | [reproduce_figure1.jl](figures/reproduce_figure1.jl) | [plot_figure1.jl](plotters/plot_figure1.jl) |
| 2 | Franck-Condon dynamics and yields | [reproduce_figure2.jl](figures/reproduce_figure2.jl) | [plot_figure2.py](plotters/plot_figure2.py) |
| 3 | Dynamics-independent operator-action validation | [reproduce_figure3.jl](figures/reproduce_figure3.jl) | [plot_figure3.py](plotters/plot_figure3.py) |
| 4 | Incoherent-radiation dynamics and yields | [reproduce_figure4.jl](figures/reproduce_figure4.jl) | [plot_figure4.py](plotters/plot_figure4.py) |
| 5 | Complete vibronic operator comparison | [reproduce_figure5.jl](figures/reproduce_figure5.jl) | [plot_figure5.py](plotters/plot_figure5.py) |

```sh
# Figure 4 with four snapshots and yields through 125 fs.
julia --project=. run.jl --figure 4 --snapshots 5,25,75,125 --end-fs 125

# Figure 5 through 1 ps for both preparations.
julia --project=. run.jl --figure 5 --end-fs 1000

# Individual entry files also run directly.
julia --project=. figures/reproduce_figure2.jl
```

Use `--figures 2,4` for several figures, or `--fc-end-fs` and `--rad-end-fs`
for separate time limits. Custom runs go to `runs/custom_<id>/`.
Use `--output PATH` to choose another folder and `--help` for all options.
Figure 5 needs substantial temporary storage. `--dry-run` estimates it without
running the calculation.

## Settings and Replotting

[settings.toml](settings.toml) contains the model and numerical parameters.
Defaults use 10 million trajectories per preparation and a 1 fs timestep.
Automatic threading selects `min(8, Sys.CPU_THREADS)`, which is four on the
reference M2. Use `--threads 8` to match the reference timing configuration.

To plot saved results without repeating the calculations:

```sh
julia --project=. plot.jl          # all five figures
julia --project=. plot.jl 2 4      # Figures 2 and 4 only
julia --project=. plot.jl 2 --output runs/my_run
```

## Code

[TwoStateTwoMode.jl](TwoStateTwoMode.jl) defines the molecule and DVR basis.
[bath.jl](bath.jl) and [launch.jl](launch.jl) collect the baths and preparations.
The numerical engines are in `mash/src/` and `quantum/src/`, operator reconstruction
in `readout/`, and rendering in `plotters/`.

Run numerical tests with `julia --project=. -e 'using Pkg; Pkg.test()'`.

<details>
<summary>Appendix Figure A3</summary>

A3 requires a separate 3 ps run. Generate the densities, export the six endpoints,
then render them:

```sh
julia --project=. run.jl --figures 2,4 --end-fs 3000 --output runs/a3
MASH_BR_RUN_ROOT="$PWD/runs/a3" julia --project=. scripts/readout.jl \
  endpoints "$PWD/runs/a3/output/endpoints"
"$PYTHON_EXE" plotters/plot_figureA3.py \
  --fc runs/a3/output/endpoints/fc_mash.npz runs/a3/output/endpoints/fc_psbr.npz runs/a3/output/endpoints/fc_sbr.npz \
  --rad runs/a3/output/endpoints/rad_mash.npz runs/a3/output/endpoints/rad_psbr.npz runs/a3/output/endpoints/rad_sbr.npz \
  --output-dir runs/a3/output/paper/figures
```

</details>

## License

[MIT](LICENSE). Farhan T. Chowdhury and Amro Dodin.
Citation metadata are in [CITATION.cff](CITATION.cff).
