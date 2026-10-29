# band-reduction-numerics

Code for the numerical experiments of

> G. Bal, P. Cazeaux, D. Massatt, S. Quinn, *Effective Hamiltonians and asymptotic band coupling*.

It reproduces Figures 1–3 (Section 4, "Numerical simulations") and Figures SM1–SM5 (Section SM5 of
the supplementary material, "Numerical experiments on the effective Hamiltonian").

## Requirements

Julia 1.12 or later (tested with 1.13.2). The package versions are pinned in `Manifest.toml`:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Running

```sh
sh run_all.sh                      # all experiments, then all figures
sh run_all.sh chains figures       # selected steps
```

The tables (tab-separated `.tsv`, one header line) are written to `output/data_*/`, the figures to
`output/figures/`, the logs to `output/logs/`. Each step uses all cores (`julia -t auto`; set
`THREADS` to limit them); do not run steps concurrently. Results are saved per value of δ as soon
as they are computed, and a step that is run again skips the values already saved: existing data
files are never overwritten, so delete a data directory to recompute it.

| Step | Script | Data directory | Figures |
|---|---|---|---|
| `chains` | `ssh_barrier.jl`, `flat_band_conv.jl` | `data_conv` | 1 |
| `kekule_conv` | `kekule_conv.jl` | `data_kekule_A2_conv` | 2, SM1 |
| `kekule_zm` | `kekule_zero_mode.jl` | `data_kekule_A2_zm` | 2 |
| `kekule_scatter` | `kekule_scatter.jl` | `data_kekule_A2` | 2, SM5 |
| `plasma_interface` | `plasma_interface.jl` | `data_interface_kz0.4` | 3, SM1 |
| `plasma_ramp` | `plasma_ramp_compare.jl` | `data_kz0.4` | SM5 |
| `longtime` | `ssh_longtime.jl` | `data_longtime` | SM2 |
| `flat_longtime` | `flat_dichotomy.jl` | `data_longtime` | SM3 |
| `rates_chains` | `sm_rates_chains.jl` | `data_sm` | SM1 |
| `rates_plasma` | `sm_rates_plasma.jl` | `data_sm` | SM1 |
| `rates_kekule` | `sm_rates_kekule.jl` | `data_sm` | SM1 |
| `cutoff` | `kekule_cutoff.jl` | `data_sm` | SM4 |
| `allsectors_plasma` | `sm_allsectors_plasma.jl` | `data_sm` | SM5 |
| `allsectors_kekule` | `sm_allsectors_kekule.jl` | `data_sm` | SM5 |
| `figures` | `figures_main.jl`, `figures_supplement.jl` | | all |

The parameters of each experiment are set in its script; the Kekulé and plasma-ramp scripts
read theirs from the environment, as set in `run_all.sh`. The header of each script states what it
computes and which error it reports.

## Layout

- `src/BandReduction.jl`: periodic Fourier grids, Weyl quantization of matrix-valued symbols,
  interpolation onto lattice points, Krylov exponentials.
- `src/CoupledSSH.jl`, `src/FlatBand.jl`, `src/Kekule.jl`, `src/Plasma.jl`: the four models
  (tight-binding Hamiltonian or, for the cold plasma, the continuous microscopic problem; symbol
  coefficients and macroscopic operators).
- `src/Constructions.jl`: model-independent constructions on the macroscopic grid: the expansion
  with prescribed or band-adapted data to order p, the operators S_j, the effective Hamiltonians
  and the construction of Theorem 2.18 for p = 2, 3, the frequency cutoff, and data in all sectors.
- `src/LongTime.jl`: evaluation at long times without time stepping (effective Hamiltonians
  diagonalized; the expansion with p = 2 in closed form).
- `src/DataIO.jl`: reading and writing the tables.
- `scripts/`: one script per experiment (`*_setup.jl` hold setups shared by several), and the two
  figure scripts.

## References to the paper

Section, figure and equation numbers are those of the version of 29 October 2026. Comments in the
code also cite results by their LaTeX labels:

| Label | Result |
|---|---|
| `thm:main_higher_order` | Theorem 2.5 |
| `def:single` | Definition 2.11 |
| `eq:dressed` | Equation (21) |
| `eq:def_rH` | Equation (40) |
| `prop:rH` | Theorem 2.18 |
| `rem:all_sectors` | Remark 2.19 |
| `rem:rH_expansion` | Remark 2.20 |
| `cor:rH_eps` | Corollary 2.21 |
| `lem:Pi_S` | Lemma 2.22 |
| `prop:pde_class` | Proposition 3.2 |
| `rem:pde_class_gain` | Remark 3.3 |
| `eq:num_reduced` | Equation (81) |

## License

MIT; see `LICENSE`.
