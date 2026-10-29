#!/bin/sh
# Runs the experiments behind Figures 1-3 (Section 4) and SM1-SM5 (Section SM5) one after the
# other, then draws the figures into output/figures. Tables go to output/data_*/, logs to
# output/logs/.
#
#   sh run_all.sh                  # every step, in the order below
#   sh run_all.sh chains figures   # selected steps only
#
# Each step uses all cores (julia -t auto): do not run steps concurrently. Results are saved per δ,
# and a step that is run again skips the values of δ already saved (existing files are never
# overwritten). Set JULIA to choose the Julia binary, THREADS to limit the number of threads.
set -e
cd "$(dirname "$0")"
JULIA=${JULIA:-julia}
THREADS=${THREADS:-auto}
mkdir -p output/logs

# Kekulé-O vortex, setup A2: vortex Δ₀ = 1, w = 1, R = 9; packet ζ₀ = 1.25, σ = 2.5, X₀ = (−5, 0);
# torus [−12√3, 12√3) × [−15, 15) with 153 × 111 macroscopic modes; T ≤ 9.
kekule_env() {
  export KEK_DELTA0=1 KEK_W=1 KEK_ZETA0=1.25 KEK_SIGMA=2.5 KEK_X0=-5 KEK_B=0 KEK_S=1 KEK_TMAX=9
  export KEK_R=9 KEK_L1N=24 KEK_L2=15 KEK_N1=153 KEK_N2=111
}

# run <log name> <data dir> <script> [VAR=value ...]
run() {
  name=$1 dir=$2 script=$3; shift 3
  echo "$(date '+%F %T')  $name  ->  output/$dir"
  env "$@" BANDRED_DATADIR=output/$dir "$JULIA" --project=. -t "$THREADS" scripts/$script.jl \
    > output/logs/$name.log 2>&1 || { echo "  failed, see output/logs/$name.log"; exit 1; }
}

step() {
  case $1 in
    # ---- Section 4 ----
    chains)           run ssh_barrier data_conv ssh_barrier
                      run flat_band_conv data_conv flat_band_conv ;;                        # Figure 1
    kekule_conv)      kekule_env; run kekule_conv data_kekule_A2_conv kekule_conv ;;         # Figures 2, SM1
    kekule_zm)        kekule_env; run kekule_zero_mode data_kekule_A2_zm kekule_zero_mode ;; # Figure 2
    kekule_scatter)   kekule_env; run kekule_scatter data_kekule_A2 kekule_scatter \
                        KEK_TSNAP=0,3,6,9 KEK_TAG=A2 ;;                                      # Figures 2, SM5
    plasma_interface) run plasma_interface data_interface_kz0.4 plasma_interface ;;          # Figures 3, SM1
    plasma_ramp)      run plasma_ramp_compare data_kz0.4 plasma_ramp_compare \
                        PLASMA_KZ=0.4 PLASMA_OMAX=1.2 ;;                                     # Figure SM5
    # ---- Section SM5 ----
    longtime)         run ssh_longtime data_longtime ssh_longtime LT_KMAX=7 ;;               # Figure SM2
    flat_longtime)    run flat_dichotomy data_longtime flat_dichotomy ;;                     # Figure SM3
    rates_chains)     run sm_rates_chains data_sm sm_rates_chains ;;                         # Figure SM1
    rates_plasma)     run sm_rates_plasma data_sm sm_rates_plasma ;;                         # Figure SM1
    rates_kekule)     kekule_env; run sm_rates_kekule data_sm sm_rates_kekule ;;             # Figure SM1
    cutoff)           kekule_env; run kekule_cutoff data_sm kekule_cutoff ;;                 # Figure SM4
    allsectors_plasma) run sm_allsectors_plasma data_sm sm_allsectors_plasma \
                        SM_PORD=3 PLASMA_KZ=0.4 PLASMA_OMAX=1.2 ;;                           # Figure SM5
    allsectors_kekule) kekule_env; run sm_allsectors_kekule data_sm sm_allsectors_kekule ;;  # Figure SM5
    # ---- figures ----
    figures)          echo "$(date '+%F %T')  figures  ->  output/figures"
                      "$JULIA" --project=. scripts/figures_main.jl > output/logs/figures_main.log 2>&1
                      "$JULIA" --project=. scripts/figures_supplement.jl > output/logs/figures_supplement.log 2>&1 ;;
    *)                echo "unknown step: $1"; exit 1 ;;
  esac
}

ALL="chains kekule_conv kekule_zm kekule_scatter plasma_interface plasma_ramp longtime flat_longtime
     rates_chains rates_plasma rates_kekule cutoff allsectors_plasma allsectors_kekule figures"
"$JULIA" --project=. -e 'using Pkg; Pkg.instantiate()'
for s in ${@:-$ALL}; do
  (step "$s")
done
echo "$(date '+%F %T')  done"
