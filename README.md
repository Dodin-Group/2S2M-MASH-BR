# 2S2M MASH-BR

Code for comparing coordinate space wavepacket dynamics for the two-state, two-mode model of retinal photoisomerisation, obtained through Bloch-Redfield master equation approaches and through the mapping approach to surface hopping (MASH). The repository reproduces Figures 1 and 3–8 of the study:

**Nonclassicality and noise-induced coherences in coordinate-resolved vibronic motion** ([arXiv:2612.51159](https://arxiv.org/abs/2612.51159))

All numerical calculations in Julia, figures use CairoMakie and matplotlib.

## Installation

Requires Julia 1.12, Python 3.10-3.12, and LaTeX with `dvipng` for figure labels. Figures 4, 5 and 7 also use `pdftex` and Poppler’s `pdftoppm`.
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

The reference run used an 8-core M2 Mac with 24 GB RAM and `--threads 8`.
It took 39 min 26 s including startup and dependency checks (34 min 24 s for the timed stages).
Allow about **51 GiB of free disk** for a fresh full paper run.

Use `--dry-run` to see dependencies and a disk estimate for your selection. The full
calculation shares the DVR basis, quantum propagations and MASH trajectories
between figures.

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

Tuning-mode Wigner plots --> wigner_slice.jl -------------> Figure 4
Torsional Wigner plots ---> torsion.jl ------------------> Figures 5 and 7
```

MASH propagation does not use the DVR basis. MASH Wigner plots use direct trajectory bins.

## Reproducing Paper Figures

```sh
julia --project=. run.jl
```

On macOS, `./run.command` keeps the computer awake for the run. PDFs and PNGs named `fig1` and `fig3` through `fig8` are saved in `output/paper/figures/`.
Completed calculations are reused when their inputs match. Add `--fresh` to rerun.

## Data

Paper data are available on [Zenodo](https://doi.org/10.5281/zenodo.25395050).

## Individual Figures

Each figure runs its required calculations automatically.

| Figure | Calculation | Individual runner |
|---|---|---|
| 1 | Vibronic eigenstructure | [reproduce_figure1.jl](figures/reproduce_figure1.jl) |
| 3 | FC coordinate densities and conditioned yield | [reproduce_figure3.jl](figures/reproduce_figure3.jl) |
| 4 | FC tuning-mode Wigner distributions | [reproduce_figure4.jl](figures/reproduce_figure4.jl) |
| 5 | FC torsional Wigner distributions at x = 0 | [reproduce_figure5.jl](figures/reproduce_figure5.jl) |
| 6 | Radiative coordinate response and conditioned yield | [reproduce_figure6.jl](figures/reproduce_figure6.jl) |
| 7 | Full-state radiative torsional Wigner distributions at x = 0 | [reproduce_figure7.jl](figures/reproduce_figure7.jl) |
| 8 | Pairwise vibronic operator distances | [reproduce_figure8.jl](figures/reproduce_figure8.jl) |

The coordinate and Wigner plots share the same snapshot times for each preparation.
The defaults are 0, 20, 70 and 100 fs for FC (Figures 3–5) and 25, 50, 100 and 200 fs for incoherent excitation (Figures 6 and 7).
To change them, specify four increasing integer times in fs.
The simulation advances in 1 fs steps and saves operators every 2 fs by default.
Snapshots at odd times such as 25 fs are evaluated directly.

```sh
julia --project=. figures/reproduce_figure4.jl --snapshots 0,10,35,100
julia --project=. figures/reproduce_figure7.jl --snapshots 2,25,75,150
julia --project=. run.jl --figures 5,7 --fc-snapshots 0,10,35,100 --rad-snapshots 2,25,75,150
```

Use `--end-fs` to set the final simulation time in femtoseconds, `--output PATH` for
a specific run directory, and `--help` for separate FC/radiation options.

## Settings and Replotting

[settings.toml](settings.toml) contains the model and numerical parameters.
Defaults use 10 million trajectories per preparation and a 1 fs timestep.
Automatic threading selects `min(8, Sys.CPU_THREADS)`, which is four on the
reference M2. Use `--threads 8` to match the reference timing configuration.

To plot saved results without repeating the calculations:

```sh
julia --project=. plot.jl          # all seven numerical figures
julia --project=. plot.jl 5 7      # both torsional Wigner figures
julia --project=. plot.jl 4 --output runs/my_run
```

## Code

[TwoStateTwoMode.jl](TwoStateTwoMode.jl) constructs the two-state, two-mode vibronic Hamiltonian in a DVR basis.
[bath.jl](bath.jl) and [launch.jl](launch.jl) collect the baths and preparations.
The numerical engines are in `mash/src/` and `quantum/src/`, operator reconstruction
in `readout/`, and rendering in `plotters/`.

Run numerical tests with `julia --project=. -e 'using Pkg; Pkg.test()'`.

<details>
<summary>Optional figures</summary>

Figure 2 requires pdfLaTeX with TikZ, `standalone` and Latin Modern. S4 requires a separate 3 ps run.

```sh
julia --project=. run.jl --figure 2
julia --project=. run.jl --figures S1,S2,S3 --output runs/si
julia --project=. run.jl --figure S4 --output runs/s4
julia --project=. run.jl --figures S5,S6,S7 --output runs/si
```

</details>

## License

[CC BY-NC 4.0](LICENSE). Farhan T. Chowdhury and Amro Dodin.
Citation metadata are in [CITATION.cff](CITATION.cff).
