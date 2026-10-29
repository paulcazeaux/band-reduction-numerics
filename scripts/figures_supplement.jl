# Figures of Section SM5 of the supplementary material (text width 5.125in):
#   sm_fig_rates.pdf       Figure SM1, rates up to p = 3, four models (output/data_sm: sm_rates_*.jl; p = 2
#                          references from output/data_kekule_A2_conv, output/data_interface_kz0.4)
#   sm_fig_longtime.pdf    Figure SM2, range of validity, two coupled SSH chains (output/data_longtime: ssh_longtime.jl)
#   sm_fig_flat.pdf        Figure SM3, flat vs dispersive sectors, SSH chain + flat band (output/data_longtime:
#                          flat_dichotomy.jl)
#   sm_fig_cutoff.pdf      Figure SM4, frequency cutoff, Kekulé zero mode (output/data_sm: kekule_cutoff.jl)
#   sm_fig_allsectors.pdf  Figure SM5, data in all sectors, plasma ramp and Kekulé scattering (output/data_sm:
#                          sm_allsectors_*.jl; prescribed-data references from output/data_kz0.4, output/data_kekule_A2)
#   sm_longtime_table.tex, sm_num_values.tex   measured thresholds T★ and rates (not shown in the paper; for
#                          comparing runs)
# Style as in figures_main.jl.
#
#   julia --project=. scripts/figures_supplement.jl [figdir]      (default figdir: output/figures)

include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))
using CairoMakie, Printf

figdir = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "..", "output", "figures")
isdir(figdir) || mkpath(figdir)
odir(d) = joinpath(@__DIR__, "..", "output", d)
ddir = odir("data_longtime")
sdir = odir("data_sm")
values_io = IOBuffer()          # \newcommand lines for sm_num_values.tex
defval(name, x; fmt="%.3g") = println(values_io, "\\newcommand{\\$name}{", Printf.format(Printf.Format(fmt), x), "}")

const inch = 96
const textwidth = 5.125inch
set_theme!(theme_latexfonts(); fontsize=12,
           Axis=(xgridvisible=false, ygridvisible=false, titlesize=12, titlefont=:regular,
                 xticklabelsize=10, yticklabelsize=10),
           Legend=(framevisible=false, labelsize=11, patchsize=(18, 8), rowgap=0, colgap=12),
           Lines=(linewidth=1.2,), Scatter=(markersize=6,))
const wong = Makie.wong_colors()
# constructions: colours and markers as in figures_main.jl
const st_c1p2 = (color=wong[2], marker=:diamond, ls=:solid)
const st_c2   = (color=wong[2], marker=:diamond, ls=:dash)
const st_rH   = (color=wong[3], marker=:utriangle, ls=:solid)
const st_rH2  = (color=wong[4], marker=:circle, ls=:solid)
const st_noH2 = (color=wong[4], marker=:circle, ls=:dash)
# one shade per δ (darker = smaller δ)
shade(c, i, m) = RGBAf(Makie.to_color(c).r, Makie.to_color(c).g, Makie.to_color(c).b, 0.35 + 0.65(i - 1)/max(m - 1, 1))

have(file, ns) = [n for n in ns if isfile(joinpath(ddir, "$(file)_$n.tsv"))]
pow2ticks(vals) = (lo = floor(Int, log2(minimum(vals))); hi = ceil(Int, log2(maximum(vals)));
                   ks = lo:max(1, (hi - lo) ÷ 5):hi; (2.0 .^ ks, [L"2^{%$k}" for k in ks]))
function decade_ticks(vals)
  lo, hi = floor(Int, log10(minimum(vals))), ceil(Int, log10(maximum(vals)))
  ts = filter(t -> minimum(vals)/1.5 ≤ t ≤ 1.5maximum(vals), [10.0^k for k in lo:hi])
  return (ts, [L"10^{%$(round(Int, log10(t)))}" for t in ts])
end

"First time at which y(T) reaches the level, by log-log interpolation (NaN if never)."
function first_crossing(T, y, level)
  k = findfirst(i -> i > 1 && T[i] > 0 && y[i] ≥ level, eachindex(y))
  k === nothing && return NaN
  (T[k-1] == 0 || y[k-1] ≥ level) && return T[k]
  s = (log(level) - log(y[k-1])) / (log(y[k]) - log(y[k-1]))
  return exp(log(T[k-1]) + s*(log(T[k]) - log(T[k-1])))
end

########################################
# Range of validity: SSH chains
########################################
let ns = have("ssh_longtime_errors", [8, 16, 32, 64, 128])
  if length(ns) < 2
    @warn "ssh_longtime: not enough data ($ns)"
  else
    tabs = Dict(n => load_table("ssh_longtime_errors_$n"; dir=ddir) for n in ns)
    fig = Figure(size=(textwidth, 2.5inch), figure_padding=(2, 8, 2, 2))
    ax = Axis(fig[1, 1]; xscale=log10, yscale=log10, xlabel=L"T", ylabel=L"\text{relative error}/\delta^2",
              title="error rescaled by δ²")
    allT, ally = Float64[], Float64[]
    for (i, n) in enumerate(sort(ns; rev=false)), (st, col) in ((st_c1p2, "c1p2"), (st_rH, "rH"))
      t = tabs[n]; k = (t["T"] .> 0) .& (t[col] .< 1)
      y = t[col][k] .* n^2
      lines!(ax, t["T"][k], y; color=shade(st.color, i, length(ns)), linestyle=st.ls)
      append!(allT, t["T"][k]); append!(ally, y)
    end
    Tg = [0.25, maximum(allT)]
    lines!(ax, Tg, 0.8 .* Tg; color=:black, linestyle=:dot, linewidth=0.8)
    lines!(ax, Tg, 0.3 .* Tg.^2; color=:black, linestyle=:dashdot, linewidth=0.8)
    ylims!(ax, 0.1, 4maximum(ally)); xlims!(ax, 0.25, maximum(allT))
    ax.xticks = decade_ticks(allT); ax.yticks = decade_ticks(filter(>(0.1), ally))
    # threshold times
    level = 0.1
    δs = 1 ./ sort(ns)
    ax2 = Axis(fig[1, 2]; xscale=log2, yscale=log10, xreversed=true, xlabel=L"\delta",
               ylabel=L"T_\star", title=@sprintf("time to reach %d%% error", round(Int, 100level)),
               xticks=(δs, [L"2^{%$(round(Int, log2(d)))}" for d in δs]))
    Tstar = Dict(col => [first_crossing(tabs[n]["T"], tabs[n][col], level) for n in sort(ns)]
                 for col in ("c1p2", "c2", "c3", "rH"))
    for (st, col) in ((st_c1p2, "c1p2"), (st_c2, "c2"), (st_rH, "rH"))
      y = Tstar[col]; ok = .!isnan.(y)
      lines!(ax2, δs[ok], y[ok]; color=st.color, linestyle=st.ls)
      scatter!(ax2, δs[ok], y[ok]; color=st.ls == :dash ? :white : st.color, strokecolor=st.color,
               strokewidth=1, marker=st.marker)
    end
    for (col, q) in (("c1p2", 1), ("rH", 2))
      y = Tstar[col]; j = findlast(!isnan, y)
      j === nothing || lines!(ax2, δs, 0.5y[j] .* (δs ./ δs[j]).^(-q); color=:black, linestyle=:dot, linewidth=0.8)
    end
    ax2.yticks = decade_ticks(filter(!isnan, vcat(values(Tstar)...)))
    elem(st; open=false) = [LineElement(color=st.color, linestyle=st.ls),
                            MarkerElement(color=open ? :white : st.color, strokecolor=st.color, strokewidth=1, marker=st.marker)]
    Legend(fig[2, 1:2], [elem(st_c1p2), elem(st_c2; open=true), elem(st_rH),
                         LineElement(color=:black, linestyle=:dot), LineElement(color=:black, linestyle=:dashdot)],
           ["prescribed data, p = 2", "band-adapted data, p = 2", "effective Hamiltonian, p = 2",
            L"T,\ \delta^{-1},\ \delta^{-2}", L"T^2"]; orientation=:horizontal, nbanks=2, tellheight=true, tellwidth=false)
    rowgap!(fig.layout, 4)
    save(joinpath(figdir, "sm_fig_longtime.pdf"), fig); println("wrote sm_fig_longtime.pdf")
    open(joinpath(figdir, "sm_longtime_table.tex"), "w") do io
      println(io, "% Generated by figures_supplement.jl -- do not edit by hand. T_* at $(level) relative error.")
      println(io, "\\begin{tabular}{l ", "c "^length(ns), "}\n\\toprule")
      println(io, "\$\\delta\$ & ", join(["\$2^{$(round(Int, log2(d)))}\$" for d in δs], " & "), " \\\\\n\\midrule")
      for (lab, col) in (("prescribed, \$p = 2\$", "c1p2"), ("band-adapted, \$p = 2\$", "c2"),
                         ("reduced model", "c3"), ("effective Hamiltonian, \$p = 2\$", "rH"))
        println(io, lab, " & ", join([isnan(x) ? "--" : @sprintf("%.3g", x) for x in Tstar[col]], " & "), " \\\\")
      end
      println(io, "\\bottomrule\n\\end{tabular}")
    end
    for col in ("c1p2", "c2", "rH")
      y = Tstar[col]; ok = findall(!isnan, y)
      length(ok) ≥ 2 && @printf("T_* ∝ δ^q (%s), last two δ: q = %.2f\n", col, log(y[ok[end]]/y[ok[end-1]]) / log(δs[ok[end]]/δs[ok[end-1]]))
    end
  end
end

########################################
# Flat vs dispersive sectors: SSH chain + flat band (the rates at T = 4 are in sm_fig_rates)
########################################
let ns = intersect(have("flat_dichotomy_flat", [8, 16, 32, 64, 128]), have("flat_dichotomy_chain", [8, 16, 32, 64, 128]))
  if length(ns) < 2
    @warn "flat_dichotomy: not enough data ($ns)"
  else
    ns = sort(ns)
    fl = Dict(n => load_table("flat_dichotomy_flat_$n"; dir=ddir) for n in ns)
    ch = Dict(n => load_table("flat_dichotomy_chain_$n"; dir=ddir) for n in ns)
    cflat, cchain = wong[6], wong[1]
    fig = Figure(size=(textwidth, 2.35inch), figure_padding=(2, 8, 2, 2))
    # (a) Sobolev ratio vs δT
    ax = Axis(fig[1, 1]; xlabel=L"\delta T", ylabel=L"\Vert\partial_X U\Vert/\Vert U\Vert", title="momentum spread")
    for (i, n) in enumerate(ns)
      for (t, c) in ((fl[n], cflat), (ch[n], cchain))
        k = t["T"] .> 0
        lines!(ax, t["T"][k] ./ n, t["h1_w"][k]; color=shade(c, i, length(ns)))
        scatter!(ax, t["T"][k][1:4:end] ./ n, t["h1_lattice"][k][1:4:end]; color=:white,
                 strokecolor=shade(c, i, length(ns)), strokewidth=1, marker=:circle, markersize=4)
      end
    end
    xlims!(ax, 0, maximum(fl[ns[end]]["T"]) / ns[end])
    # (b) error (p = 2) / (δ²T) vs δT
    ax2 = Axis(fig[1, 2]; xscale=log10, xlabel=L"\delta T", ylabel=L"\text{error}/(\delta^2 T)", title="p = 2")
    for (i, n) in enumerate(ns), (t, c) in ((fl[n], cflat), (ch[n], cchain))
      k = (t["T"] .≥ 1) .& (t["rH"] .< 0.5)
      lines!(ax2, t["T"][k] ./ n, t["rH"][k] .* n^2 ./ t["T"][k]; color=shade(c, i, length(ns)))
    end
    # (c) error (p = 3) / (δ³T) vs δT, flat datum
    ax3 = Axis(fig[1, 3]; xscale=log10, yscale=log10, xlabel=L"\delta T", ylabel=L"\text{error}/(\delta^3 T)",
               title="flat band, p = 3")
    v3 = Float64[]
    for (i, n) in enumerate(ns)
      t = fl[n]; k = (t["T"] .≥ 1) .& (t["rH2"] .< 0.5)
      y = t["rH2"][k] .* n^3 ./ t["T"][k]; append!(v3, y)
      lines!(ax3, t["T"][k] ./ n, y; color=shade(cflat, i, length(ns)))
    end
    ax3.yticks = decade_ticks(v3)
    ax2.xticks = ax3.xticks = decade_ticks([1/ns[end], maximum(fl[ns[end]]["T"]) / ns[end]])
    Legend(fig[2, 1:3],
           [LineElement(color=cflat), LineElement(color=cchain),
            MarkerElement(color=:white, strokecolor=:black, strokewidth=1, marker=:circle, markersize=4)],
           [L"\mathrm{flat\ band}\ (\mathcal{L}_0)", L"\mathrm{chain}\ (\mathcal{L}_1)", "tight-binding"];
           orientation=:horizontal, tellheight=true, tellwidth=false)
    rowgap!(fig.layout, 4)
    save(joinpath(figdir, "sm_fig_flat.pdf"), fig); println("wrote sm_fig_flat.pdf")
    defval("smFlatDriftEnd", fl[ns[end]]["h1_lattice"][end]; fmt="%.2f")
  end
end

"Value of column col at time T in table t (NaN if absent)."
at(t, col, T) = (haskey(t, col) || return NaN; k = findfirst(x -> isapprox(x, T), t["T"]); k === nothing ? NaN : t[col][k])
tryload(name, dir) = isfile(joinpath(dir, name * ".tsv")) ? load_table(name; dir=dir) : nothing
rate(δs, y) = (ok = findall(isfinite, y); length(ok) < 2 ? NaN : log(y[ok[end-1]]/y[ok[end]]) / log(δs[ok[end-1]]/δs[ok[end]]))
openmarker(st) = st.ls == :dash
function curve_δ!(ax, δs, y, st)
  ok = isfinite.(y) .& (y .> 0)
  count(ok) == 0 && return
  lines!(ax, δs[ok], y[ok]; color=st.color, linestyle=st.ls)
  scatter!(ax, δs[ok], y[ok]; color=openmarker(st) ? :white : st.color, strokecolor=st.color, strokewidth=1, marker=st.marker)
end
function guide!(ax, δs, y, q)
  ok = findall(v -> isfinite(v) && v > 0, y)
  isempty(ok) && return
  j = ok[end]
  lines!(ax, δs, 0.5y[j] .* (δs ./ δs[j]).^q; color=:black, linestyle=:dot, linewidth=0.8)
end
δaxis!(ax, δs) = (ax.xticks = (δs, [L"2^{%$(round(Int, log2(d)))}" for d in δs]))

########################################
# Rates up to p = 3, four models
########################################
const st_p3 = st_rH2
const st_noterm = st_noH2
let
  # (name, title, T, ns, loader n -> Dict(curve => value))
  panels = [
    ("SSH", "two SSH chains, T = 12", 12.0, [8, 16, 32, 64, 128], function (n)
        t = tryload("sm_rates_ssh_$n", sdir); t === nothing && return nothing
        Dict(c => at(t, c, 12.0) for c in ("c1p2", "c2", "rH2", "rH3", "c1p3", "c2p3"))
      end),
    ("Flat", "flat band, T = 4", 4.0, [8, 16, 32, 64, 128], function (n)
        t = tryload("sm_rates_flat_$n", sdir); t === nothing && return nothing
        Dict(c => at(t, c, 4.0) for c in ("c1p2", "c2", "rH2", "rH3", "rH3_noterm", "c1p3", "c2p3"))
      end),
    ("Kek", "Kekulé vortex, T = 9", 9.0, [8, 16, 32, 64], function (n)
        a = tryload("kekule_conv_errors_$n", odir("data_kekule_A2_conv")); b = tryload("sm_rates_kekule_$n", sdir)
        (a === nothing || b === nothing) && return nothing
        Dict("c1p2" => at(a, "c1p2", 9.0), "c2" => at(a, "c2", 9.0), "rH2" => at(a, "c3", 9.0),
             "rH3" => at(b, "rH3", 9.0), "c1p3" => at(a, "c1p3", 9.0), "c2p3" => at(b, "c2p3", 9.0))
      end),
    ("Plasma", "plasma interface, T = 20", 20.0, [16, 32, 64, 128, 256], function (n)
        a = tryload("plasma_interface_errors_$n", odir("data_interface_kz0.4")); b = tryload("sm_rates_plasma_$n", sdir)
        (a === nothing || b === nothing) && return nothing
        Dict("c1p2" => at(a, "c1p2", 20.0), "c2" => at(a, "c2", 20.0), "rH2" => at(b, "rH2", 20.0), "rH3" => at(b, "rH3", 20.0))
      end)]
  fig = Figure(size=(textwidth, 4.6inch), figure_padding=(2, 8, 2, 2))
  for (ip, (name, title, T, ns, load)) in enumerate(panels)
    ax = Axis(fig[(ip - 1) ÷ 2 + 1, (ip - 1) % 2 + 1]; xscale=log2, yscale=log10, xreversed=true,
              xlabel=L"\delta", ylabel="relative error", title=title)
    ds = [(n, load(n)) for n in ns]
    ds = [(n, d) for (n, d) in ds if d !== nothing]
    if length(ds) < 2
      @warn "rates, $name: not enough data"
      continue
    end
    δs = [1/n for (n, _) in ds]
    col(c) = [get(d, c, NaN) for (_, d) in ds]
    vals = Float64[]
    for (c, st) in (("c1p2", st_c1p2), ("c2", st_c2), ("rH2", st_rH), ("rH3", st_p3), ("rH3_noterm", st_noterm))
      y = col(c); curve_δ!(ax, δs, y, st); append!(vals, filter(v -> isfinite(v) && v > 0, y))
    end
    guide!(ax, δs, col("rH2"), 2); guide!(ax, δs, col("rH3"), 3)
    δaxis!(ax, δs); isempty(vals) || (ax.yticks = decade_ticks(vals))
    for (c, tag) in (("c1p2", "Pre"), ("c2", "Ada"), ("rH2", "Htwo"), ("rH3", "Hthree"), ("rH3_noterm", "Noterm"),
                     ("c1p3", "Prethree"), ("c2p3", "Adathree"))
      r = rate(δs, col(c)); isfinite(r) && (defval("smRate$name$tag", r; fmt="%.2f");
                                             @printf("rates, %-6s %-10s %.2f\n", name, c, r))
    end
  end
  elem(st) = [LineElement(color=st.color, linestyle=st.ls),
              MarkerElement(color=openmarker(st) ? :white : st.color, strokecolor=st.color, strokewidth=1, marker=st.marker)]
  Legend(fig[3, 1:2], [elem(st_c1p2), elem(st_c2), elem(st_rH), elem(st_p3), elem(st_noterm),
                       LineElement(color=:black, linestyle=:dot)],
         ["prescribed data, p = 2", "band-adapted data, p = 2", "effective Hamiltonian, p = 2",
          "effective Hamiltonian, p = 3", L"\text{p = 3 without } \mathbb{H}_2\ \text{(flat band)}", L"\delta^2,\ \delta^3"];
         orientation=:horizontal, nbanks=3, tellheight=true, tellwidth=false)
  rowgap!(fig.layout, 4)
  save(joinpath(figdir, "sm_fig_rates.pdf"), fig); println("wrote sm_fig_rates.pdf")
end

########################################
# Frequency cutoff, Kekulé zero mode
########################################
let sw = tryload("sm_cutoff_sweep", sdir), sp = tryload("sm_cutoff_spectrum", sdir), pr = tryload("sm_cutoff_params", sdir),
    ns = [n for n in [8, 16, 32, 64] if isfile(joinpath(sdir, "sm_cutoff_theta_$n.tsv"))]
  if sw === nothing || sp === nothing || length(ns) < 2
    @warn "cutoff: not enough data"
  else
    fig = Figure(size=(textwidth, 2.5inch), figure_padding=(2, 8, 2, 2))
    nsw = round(Int, 1/pr["deltasweep"][1])
    ax = Axis(fig[1, 1]; xscale=log2, yscale=log10, xlabel=L"\text{cutoff frequency } 1/\varepsilon",
              ylabel="relative error", title=L"\delta = 1/%$nsw,\ T = 9",
              xticks=([0.25, 0.5, 1, 2, 4], ["1/4", "1/2", "1", "2", "4"]))
    axs = Axis(fig[1, 1]; xscale=log2, yaxisposition=:right, yticklabelsvisible=false, yticksvisible=false)
    hidespines!(axs); hidexdecorations!(axs); hideydecorations!(axs)
    # Fourier mass of the datum, rebinned to width 0.3 in |ζ|
    kb = collect(0.0:0.3:maximum(sp["k"]))
    db = [sum(sp["density"][(sp["k"] .≥ kb[i]) .& (sp["k"] .< kb[i+1])]) / 3 for i in 1:length(kb)-1]
    km = (kb[1:end-1] .+ kb[2:end]) ./ 2
    band!(axs, km, zero(db), db; color=(:gray, 0.25))
    ylims!(axs, 0, 1.1maximum(db))
    lines!(ax, sw["kappa"], sw["error_T9"]; color=:black)
    scatter!(ax, sw["kappa"], sw["error_T9"]; color=:black, marker=:rect, markersize=5)
    hlines!(ax, [sw["uncut_T9"][1]]; color=st_rH.color, linestyle=:dot, linewidth=1.2)
    xl = (minimum(sw["kappa"]) / 1.2, maximum(sw["kappa"]) * 1.2)
    xlims!(ax, xl...); xlims!(axs, xl...)
    ax.yticks = decade_ticks(sw["error_T9"])
    # error vs δ for ε = ε₀δ^θ
    ns = sort(ns)
    δs = 1 ./ ns
    th = Dict(n => load_table("sm_cutoff_theta_$n"; dir=sdir) for n in ns)
    ax2 = Axis(fig[1, 2]; xscale=log2, yscale=log10, xreversed=true, xlabel=L"\delta", ylabel="relative error",
               title=L"\varepsilon = \varepsilon_0\delta^\theta,\ T = 9")       # (right)
    cθ = [wong[5], wong[6], wong[7]]
    vals = Float64[]
    yu = [at(th[n], "uncut", 9.0) for n in ns]
    curve_δ!(ax2, δs, yu, st_rH); append!(vals, yu)
    for (i, θ) in enumerate(("0.1", "0.25", "0.4"))
      y = [at(th[n], "theta$θ", 9.0) for n in ns]; append!(vals, y)
      lines!(ax2, δs, y; color=cθ[i]); scatter!(ax2, δs, y; color=cθ[i], marker=:rect, markersize=5)
      defval("smCutRate" * ("ABC"[i:i]), rate(δs, y); fmt="%.2f")
    end
    guide!(ax2, δs, yu, 3)
    guide!(ax2, δs, [at(th[n], "theta0.4", 9.0) for n in ns], 2)
    δaxis!(ax2, δs); ax2.yticks = decade_ticks(vals)
    defval("smCutRateUncut", rate(δs, yu); fmt="%.2f")
    defval("smCutRfifty", pr["r50"][1]; fmt="%.2f"); defval("smCutRninety", pr["r90"][1]; fmt="%.2f")
    defval("smCutRninetynine", pr["r99"][1]; fmt="%.2f")
    Legend(fig[2, 1:2], [[LineElement(color=st_rH.color, linestyle=:dot), MarkerElement(color=st_rH.color, marker=st_rH.marker)],
                         [LineElement(color=:black), MarkerElement(color=:black, marker=:rect, markersize=5)],
                         [LineElement(color=cθ[1]), MarkerElement(color=cθ[1], marker=:rect)],
                         [LineElement(color=cθ[2]), MarkerElement(color=cθ[2], marker=:rect)],
                         [LineElement(color=cθ[3]), MarkerElement(color=cθ[3], marker=:rect)],
                         LineElement(color=:black, linestyle=:dot), PolyElement(color=(:gray, 0.25))],
           ["without cutoff", "with cutoff", L"\theta = 0.1", L"\theta = 0.25", L"\theta = 0.4",
            L"\delta^2,\ \delta^3", "Fourier mass of the datum"];
           orientation=:horizontal, nbanks=2, tellheight=true, tellwidth=false)
    rowgap!(fig.layout, 4)
    save(joinpath(figdir, "sm_fig_cutoff.pdf"), fig); println("wrote sm_fig_cutoff.pdf")
  end
end

########################################
# Data in all sectors: plasma ramp (k_z = 0.4) and Kekulé scattering (A2)
########################################
"Transverse norm along X₁ of an amplitude map A[i, j] (rows X₁, columns X₂): (Σ_j A²Δ)^{1/2}."
transverse(A, Δ2) = vec(sqrt.(sum(abs2, A; dims=2) .* Δ2))
let nP = 64, nK = 32
  ptag = isfile(joinpath(sdir, "sm_allsectors_plasma_p3_$nP.tsv")) ? "_p3" : ""     # p = 3 if available
  tP = tryload("sm_allsectors_plasma$(ptag)_$nP", sdir); rP = tryload("plasma_ramp_errors_prescribed_$nP", odir("data_kz0.4"))
  tK = tryload("sm_allsectors_kekule_$nK", sdir); rK = tryload("kekule_scatter_errors_plain_$nK", odir("data_kekule_A2"))
  if any(isnothing, (tP, rP, tK, rK))
    @warn "allsectors: not enough data"
  else
    fig = Figure(size=(textwidth, 4.5inch), figure_padding=(2, 8, 2, 2))
    gcol = Dict("main" => wong[1], "minus" => wong[2], "RL" => wong[3], "zero" => wong[4],
                "dirac" => wong[1], "gamma" => wong[6])
    glab = Dict("main" => L"\omega_-", "minus" => L"-\omega_-", "RL" => L"\pm\omega_R,\ \pm\omega_{L+}", "zero" => L"0",
                "dirac" => "Dirac", "gamma" => L"E_\pm")
    # (a) plasma: transverse amplitude profiles at the last snapshot, δ = 1/64
    Tl = 36
    x = load_table("sm_allsectors_plasma_x"; dir=sdir)["X"]
    Δ2 = x[2] - x[1]
    ax = Axis(fig[1, 1]; xlabel=L"X_1", ylabel="amplitude", yscale=log10, title=@sprintf("plasma ramp, T = %d", Tl))
    vals = Float64[]
    for gname in ("main", "minus", "RL", "zero")
      F = load_matrix(@sprintf("sm_allsectors_plasma%s_T%02d_%s_full", ptag, Tl, gname); dir=sdir)
      R = load_matrix(@sprintf("sm_allsectors_plasma%s_T%02d_%s_reduced", ptag, Tl, gname); dir=sdir)
      a, b = transverse(F, Δ2), transverse(R, Δ2)
      lines!(ax, x, b; color=gcol[gname])
      scatter!(ax, x[1:3:end], a[1:3:end]; color=:white, strokecolor=gcol[gname], strokewidth=1, marker=:circle, markersize=3)
      append!(vals, a)
    end
    top = maximum(vals); ylims!(ax, 1e-4top, 2top)
    vlines!(ax, [4.0]; color=:gray, linestyle=:dash, linewidth=0.8)
    ax.yticks = decade_ticks([1e-4top, top])
    # (b) plasma: per-group error vs T, prescribed p = 2 (dashed, open) vs all sectors (solid)
    ax2 = Axis(fig[1, 2]; xlabel=L"T", ylabel="relative error", yscale=log10, title=@sprintf("plasma ramp, δ = 1/%d", nP))
    v2 = Float64[]
    for gname in ("main", "minus", "RL", "zero")
      for (t, ls, open) in ((rP, :dash, true), (tP, :solid, false))
        k = isfinite.(t[gname]) .& (t["T"] .> 0)
        lines!(ax2, t["T"][k], t[gname][k]; color=gcol[gname], linestyle=ls)
        scatter!(ax2, t["T"][k], t[gname][k]; color=open ? :white : gcol[gname], strokecolor=gcol[gname], strokewidth=1,
                 marker=:circle, markersize=4)
        append!(v2, t[gname][k])
      end
    end
    ax2.yticks = decade_ticks(v2)
    # (c) Kekulé: transverse Γ-sector amplitude at T = 9, δ = 1/32
    x1 = load_table("sm_allsectors_kekule_x1"; dir=sdir)["X1"]; x2 = load_table("sm_allsectors_kekule_x2"; dir=sdir)["X2"]
    ax3 = Axis(fig[2, 1]; xlabel=L"X_1", ylabel=L"E_\pm\ \text{amplitude}", title=@sprintf("Kekulé vortex, δ = 1/%d", nK))
    for (Tk, c) in ((3, shade(wong[6], 1, 3)), (9, wong[6]))
      F = load_matrix(@sprintf("sm_allsectors_kekule_T%02d_gamma_full", Tk); dir=sdir)
      R = load_matrix(@sprintf("sm_allsectors_kekule_T%02d_gamma_reduced", Tk); dir=sdir)
      a, b = transverse(F, x2[2] - x2[1]), transverse(R, x2[2] - x2[1])
      lines!(ax3, x1, b; color=c)
      scatter!(ax3, x1[1:3:end], a[1:3:end]; color=:white, strokecolor=c, strokewidth=1, marker=:circle, markersize=3)
    end
    # (d) Kekulé: per-group error vs T, plain p = 3 (dashed, open) vs all sectors (solid)
    ax4 = Axis(fig[2, 2]; xlabel=L"T", ylabel="relative error", yscale=log10, title=@sprintf("Kekulé vortex, δ = 1/%d", nK))
    v4 = Float64[]
    for gname in ("dirac", "gamma")
      for (t, ls, open) in ((rK, :dash, true), (tK, :solid, false))
        k = isfinite.(t[gname]) .& (t["T"] .> 0)
        lines!(ax4, t["T"][k], t[gname][k]; color=gcol[gname], linestyle=ls)
        scatter!(ax4, t["T"][k], t[gname][k]; color=open ? :white : gcol[gname], strokecolor=gcol[gname], strokewidth=1,
                 marker=:circle, markersize=4)
        append!(v4, t[gname][k])
      end
    end
    ax4.yticks = decade_ticks(v4)
    Legend(fig[3, 1:2],
           vcat([LineElement(color=gcol[g]) for g in ("main", "minus", "RL", "zero", "gamma")],
                [LineElement(color=shade(wong[6], 1, 3)), MarkerElement(color=:white, strokecolor=:black, strokewidth=1, marker=:circle, markersize=4),
                 LineElement(color=:black, linestyle=:dash), LineElement(color=:black)]),
           vcat([glab[g] for g in ("main", "minus", "RL", "zero", "gamma")],
                [L"E_\pm,\ T = 3", "tight-binding", "prescribed data", "all sectors"]);
           orientation=:horizontal, nbanks=3, tellheight=true, tellwidth=false)
    rowgap!(fig.layout, 4)
    save(joinpath(figdir, "sm_fig_allsectors.pdf"), fig); println("wrote sm_fig_allsectors.pdf")
    for n in (32, 64, 128), gname in ("main", "minus", "RL", "zero", "total")
      a2 = tryload("sm_allsectors_plasma_$n", sdir); a3 = tryload("sm_allsectors_plasma_p3_$n", sdir)
      b = tryload("plasma_ramp_errors_prescribed_$n", odir("data_kz0.4"))
      b === nothing && continue
      v2 = a2 === nothing ? NaN : at(a2, gname, 36.0); v3 = a3 === nothing ? NaN : at(a3, gname, 36.0)
      @printf("plasma δ = 1/%d, %-5s at T = 36: prescribed p=2 %.2e, all sectors p=2 %.2e, p=3 %.2e\n", n, gname, at(b, gname, 36.0), v2, v3)
      n == 64 && (defval("smAllPl$(titlecase(gname))Pre", at(b, gname, 36.0)); defval("smAllPl$(titlecase(gname))Two", v2);
                  defval("smAllPl$(titlecase(gname))Three", v3))
    end
    for n in (16, 32, 64), gname in ("dirac", "gamma")
      a = tryload("sm_allsectors_kekule_$n", sdir); b = tryload("kekule_scatter_errors_plain_$n", odir("data_kekule_A2"))
      (a === nothing || b === nothing) && continue
      @printf("Kekulé δ = 1/%d, %-5s at T = 9: plain p = 3 %.2e, all sectors %.2e\n", n, gname, at(b, gname, 9.0), at(a, gname, 9.0))
      n == 32 && (defval("smAllKek$(titlecase(gname))Pre", at(b, gname, 9.0)); defval("smAllKek$(titlecase(gname))All", at(a, gname, 9.0)))
    end
  end
end

open(joinpath(figdir, "sm_num_values.tex"), "w") do io
  println(io, "% Generated by figures_supplement.jl -- do not edit by hand (numbers not shown in the paper).")
  print(io, String(take!(values_io)))
end
println("wrote sm_num_values.tex")
