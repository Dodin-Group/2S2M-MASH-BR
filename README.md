# 2S2M MASH-BR

Code for comparing coordinate space wavepacket dynamics for the two-state, two-mode model of retinal photoisomerisation, obtained through Bloch-Redfield master equation approaches and through the mapping approach to surface hopping (MASH). The repository reproduces Figures 2-8 of the study:

**Nonclassicality and noise-induced coherences in Coordinate-Resolved Vibronic Motion**

All numerical calculations in Julia, figures use CairoMakie and matplotlib.

## Data

The numerical data for Figures 2–8 are available on [Zenodo](https://doi.org/10.5281/zenodo.25187582).

## Installation

Requires Julia 1.12, Python 3.10-3.12, and LaTeX with `dvipng` for figure labels. Figures 4 and 7 also use Poppler’s `pdftoppm`.
From this directory:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHON_EXE="$PWD/.venv/bin/python"
```

For Figure 2 or the full paper run, also install its plotting dependencies:

```sh
julia --project=plotters -e 'using Pkg; Pkg.instantiate()'
```

## Requirements and Runtime

The reference run used an 8-core M2 Mac with 24 GB RAM and `--threads 8`,
took about 41 min 25 s and retained 7.24 GiB on disk.
Allow about **50 GiB of free disk** for a fresh full paper run.

Use `--dry-run` to see dependencies and a disk estimate for your selection. The full
calculation shares the DVR basis, quantum propagations and MASH trajectories
between figures.

## Pipeline at a Glance

The full paper run shares calculations between figures:

```text
TwoStateTwoMode.jl
  |
  +--> 2,578 DVR eigenstates --------------------------> Figure 2
  |      |
  |      `--> 856-state basis
  |             |
  |         bath.jl + launch.jl
  |             `-----------------------> BR ------------+
  |                                                      |
  `--> Forces                                            |
         |                                               |
       bath.jl + launch.jl                               |
       (discretised baths)                               |
         `------------------------------> MASH ----------+
                                                         |
                                  Franck-Condon and incoherent radiation
                                             /                       \
                                  Coordinate Densities         Vibronic operators
                                       and Yields            (MASH: inverse Wigner)
                                            |                         |
                                            v                         v
                                      Figures 3 and 6         Operator Comparison
                                                                      |
                                                                      v
                                                                   Figure 8

Operator Increment Check --> OperatorAction.jl -----------> Figure 5
Tuning-mode Wigner plots --> wigner_slice.jl -------------> Figures 4 and 7
```

MASH propagation does not use the DVR basis. Figure 5 is independent of the
dynamics and uses bundled operator primitives.

## Reproduce the Paper

```sh
julia --project=. run.jl
```

On macOS, `./run.command` keeps the computer awake for the run. PDFs and PNGs named `fig2` through `fig8` are saved in `output/paper/figures/`.
Completed calculations are reused when their inputs match. Add `--fresh` to rerun.

## Individual Figures

Each figure runs its required calculations automatically.

| Figure | Calculation | Individual runner |
|---|---|---|
| 2 | Vibronic eigenstructure | [reproduce_figure2.jl](figures/reproduce_figure2.jl) |
| 3 | FC coordinate densities and conditioned yield | [reproduce_figure3.jl](figures/reproduce_figure3.jl) |
| 4 | FC tuning-mode Wigner distributions | [reproduce_figure4.jl](figures/reproduce_figure4.jl) |
| 5 | Vibronic preparation and source operators | [reproduce_figure5.jl](figures/reproduce_figure5.jl) |
| 6 | Radiative coordinate response and conditioned yield | [reproduce_figure6.jl](figures/reproduce_figure6.jl) |
| 7 | Radiative tuning-mode Wigner distributions | [reproduce_figure7.jl](figures/reproduce_figure7.jl) |
| 8 | Pairwise vibronic operator distances | [reproduce_figure8.jl](figures/reproduce_figure8.jl) |

Figures 3, 4, 6 and 7 accept four increasing integer snapshot times in fs.
The Wigner defaults are 0, 20, 70 and 100 fs for FC and 25, 50, 100 and 200 fs
for radiation. The integration step is 1 fs, so an odd snapshot time is evaluated
at that step even when the usual saved-operator cadence is 2 fs.

```sh
julia --project=. figures/reproduce_figure4.jl --snapshots 0,10,35,100
julia --project=. figures/reproduce_figure7.jl --snapshots 2,25,75,150
julia --project=. run.jl --figures 4,7 --fc-snapshots 0,10,35,100 --rad-snapshots 2,25,75,150
```

Use `--end-fs` to change the exposure or relaxation horizon, `--output PATH` for
a specific run directory, and `--help` for separate FC/radiation options.

## Settings and Replotting

[settings.toml](settings.toml) contains the model and numerical parameters.
Defaults use 10 million trajectories per preparation and a 1 fs timestep.
Automatic threading selects `min(8, Sys.CPU_THREADS)`, which is four on the
reference M2. Use `--threads 8` to match the reference timing configuration.

To plot saved results without repeating the calculations:

```sh
julia --project=. plot.jl          # all seven numerical figures
julia --project=. plot.jl 4 7      # both Wigner figures
julia --project=. plot.jl 4 --output runs/my_run
```

## Code

[TwoStateTwoMode.jl](TwoStateTwoMode.jl) defines the molecule and DVR basis.
[bath.jl](bath.jl) and [launch.jl](launch.jl) collect the baths and preparations.
The numerical engines are in `mash/src/` and `quantum/src/`, operator reconstruction
in `readout/`, and rendering in `plotters/`.

Run numerical tests with `julia --project=. -e 'using Pkg; Pkg.test()'`.

<details>
<summary>SI Figure S4</summary>

S4 requires a separate 3 ps run. Generate the densities, export the six endpoints,
then render them:

```sh
julia --project=. run.jl --figures 3,6 --end-fs 3000 --output runs/s4
MASH_BR_RUN_ROOT="$PWD/runs/s4" julia --project=. scripts/readout.jl \
  endpoints "$PWD/runs/s4/output/endpoints"
"$PYTHON_EXE" plotters/plot_s4.py \
  --fc runs/s4/output/endpoints/fc_mash.npz runs/s4/output/endpoints/fc_br.npz runs/s4/output/endpoints/fc_sbr.npz \
  --rad runs/s4/output/endpoints/rad_mash.npz runs/s4/output/endpoints/rad_psbr.npz runs/s4/output/endpoints/rad_sbr.npz \
  --output-dir runs/s4/output/paper/figures
```

</details>

## License

[CC BY-NC 4.0](LICENSE). Farhan T. Chowdhury and Amro Dodin.
Citation metadata are in [CITATION.cff](CITATION.cff).
