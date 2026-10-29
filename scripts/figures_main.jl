# Figures of Section 4 of the paper (text width 5.125in), from the tables written by the
# experiment scripts:
#   numerics_chains.pdf            Figure 1, coupled chains (output/data_conv: ssh_barrier.jl, flat_band_conv.jl)
#   numerics_kekule.pdf            Figure 2, Kekulé vortex (output/data_kekule_A2_conv: kekule_conv.jl;
#                                  output/data_kekule_A2_zm: kekule_zero_mode.jl; output/data_kekule_A2: kekule_scatter.jl)
#   numerics_plasma_interface.pdf  Figure 3, cold plasma interface (output/data_interface_kz0.4: plasma_interface.jl)
# Constructions: prescribed data p = 1, 2 (c1p1, c1p2; p = 3 for the Kekulé vortex, c1p3), band-adapted data
# p = 2 (c2), reduced model (eq:num_reduced) truncated after δℍ₁ (c3). Panels whose data are missing are left empty.
#
#   julia --project=. scripts/figures_main.jl [figdir]      (default figdir: output/figures)

include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))
using CairoMakie, Printf

figdir = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "..", "output", "figures")
isdir(figdir) || mkpath(figdir)

const inch = 96                  # Makie units are CSS px; PDFs are written at 0.75 pt/px
const textwidth = 5.125inch
set_theme!(theme_latexfonts(); fontsize=12,             # 9 pt
           Axis=(xgridvisible=false, ygridvisible=false, titlesize=12, titlefont=:regular,
                 xticklabelsize=10, yticklabelsize=10),
           Legend=(framevisible=false, labelsize=11, patchsize=(18, 8), rowgap=0, colgap=12),
           Lines=(linewidth=1.2,), Scatter=(markersize=6,))

const pcolor = Dict(1 => Makie.wong_colors()[1], 2 => Makie.wong_colors()[2], 3 => Makie.wong_colors()[3])
const pmarker = Dict(1 => :rect, 2 => :diamond, 3 => :utriangle)

"Reference slope δ^q through the point (x₀, y₀), drawn below the data."
slope!(ax, δs, x₀, y₀, q) = lines!(ax, δs, y₀ .* (δs ./ x₀).^q; color=:black, linestyle=:dot, linewidth=0.8)

function δaxis(pos, δs; title, xlabel=true, ylabel=true)
  ks = round.(Int, log2.(δs))
  Axis(pos; xscale=log2, yscale=log10, title=title, xreversed=true,
       xlabel=xlabel ? L"\delta" : "", ylabel=ylabel ? "relative error" : "",
       xticks=(δs, [L"2^{%$k}" for k in ks]))
end

outdir(d) = joinpath(@__DIR__, "..", "output", d)
styles = [(col="c1p1", color=pcolor[1], marker=:rect, open=false, ls=:solid),
          (col="c1p2", color=pcolor[2], marker=:diamond, open=false, ls=:solid),
          (col="c2",   color=pcolor[2], marker=:diamond, open=true,  ls=:dash),
          (col="c3",   color=pcolor[3], marker=:utriangle, open=false, ls=:solid)]
function styled!(ax, x, y, st)
  lines!(ax, x, y; color=st.color, linestyle=st.ls)
  scatter!(ax, x, y; color=st.open ? :white : st.color, strokecolor=st.color, strokewidth=1, marker=st.marker)
end

"Ticks at powers of ten covering the values (and 2·10^k, 5·10^k if they span less than two decades)."
function decade_ticks(vals)
  lo, hi = floor(Int, log10(minimum(vals))), ceil(Int, log10(maximum(vals)))
  inrange(ts) = filter(t -> minimum(vals)/1.5 ≤ t ≤ 1.5maximum(vals), ts)
  ts = hi - lo ≥ 2 ? inrange([10.0^k for k in lo:hi]) : Float64[]
  length(ts) < 2 && (ts = inrange(sort([m*10.0^k for k in lo:hi for m in (1, 2, 5)])))
  return (ts, [t == 10.0^round(log10(t)) ? L"10^{%$(round(Int, log10(t)))}" :
               L"%$(round(Int, t/10.0^floor(log10(t))))\cdot 10^{%$(floor(Int, log10(t)))}" for t in ts])
end

elem3(st) = [LineElement(color=st.color, linestyle=st.ls),
             MarkerElement(color=st.open ? :white : st.color, strokecolor=st.color, strokewidth=1, marker=st.marker)]


legend_items = ([elem3(styles[1]), elem3(styles[2]), elem3(styles[3]), elem3(styles[4]),
                 LineElement(color=:black, linestyle=:dot), LineElement(color=:black, linestyle=:dashdot)],
                ["prescribed data, p = 1", "prescribed data, p = 2", "band-adapted data, p = 2",
                 "reduced model, first order", L"\delta^q,\ T", L"T^2"])
have_tabs(dir, file, ns) = [n for n in ns if isfile(joinpath(dir, "$(file)_$n.tsv"))]

"Error vs δ at T★ for the given columns, with reference slopes δ^q anchored on the columns of `refs`."
function delta_panel!(pos, dir, file, ns, Tstar; title, cols=styles, ylabel=true, refs=[("c1p1", 1), ("c3", 2)])
  have = have_tabs(dir, file, ns)
  length(have) ≥ 2 || return nothing
  tabs = Dict(n => load_table("$(file)_$n"; dir=dir) for n in have)
  δs = 1 ./ have
  ax = δaxis(pos, δs; title=title, xlabel=true, ylabel=ylabel)
  at(n, col) = tabs[n][col][findfirst(==(Tstar), tabs[n]["T"])]
  vals = Float64[]
  for st in cols
    haskey(tabs[have[1]], st.col) || continue
    y = [at(n, st.col) for n in have]; append!(vals, y)
    styled!(ax, δs, y, st)
  end
  for (col, q) in refs
    slope!(ax, δs, δs[end], 0.5at(have[end], col), q)
  end
  ax.yticks = decade_ticks(vals)
  return ax
end

"Error vs T at δ = 1/n for C1 p = 2, C2, C3, with guides T and T²."
function time_panel!(pos, dir, file, n; title=L"\delta = 2^{-6}", ylabel=true, guides=true)
  isfile(joinpath(dir, "$(file)_$n.tsv")) || return nothing
  t = load_table("$(file)_$n"; dir=dir)
  keep = t["T"] .> 0
  Tk = t["T"][keep]
  Tticks = [T for T in (1, 2, 5, 10, 20, 40) if minimum(Tk) ≤ T ≤ maximum(Tk)]
  maximum(Tk) < 10 && push!(Tticks, round(Int, maximum(Tk)))
  ax = Axis(pos; xscale=log10, yscale=log10, xlabel=L"T", ylabel=ylabel ? "relative error" : "",
            title=title, xticks=(Tticks, string.(Tticks)))
  marks = [k for k in eachindex(t["T"]) if keep[k] && any(isapprox(t["T"][k], m; atol=1e-9) for m in (1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 20, 24))]
  for st in styles[2:4]
    lines!(ax, Tk, t[st.col][keep]; color=st.color, linestyle=st.ls)
    scatter!(ax, t["T"][marks], t[st.col][marks]; color=st.open ? :white : st.color, strokecolor=st.color,
             strokewidth=1, marker=st.marker)
  end
  if guides
    lines!(ax, Tk, 0.5t["c3"][keep][end] .* (Tk ./ Tk[end]); color=:black, linestyle=:dot, linewidth=0.8)
    lines!(ax, Tk, 2t["c2"][keep][end] .* (Tk ./ Tk[end]).^2; color=:black, linestyle=:dashdot, linewidth=0.8)
  end
  ax.yticks = decade_ticks(vcat([t[st.col][keep] for st in styles[2:4]]...))
  return ax
end

# ---- Figure 1: coupled chains (Section 4.2) ----
let d = outdir("data_conv")
  fig = Figure(size=(textwidth, 4.4inch), figure_padding=(2, 8, 2, 2))
  delta_panel!(fig[1, 1], d, "ssh_barrier_errors", [8, 16, 32, 64, 128], 12.0; title="SSH chains, T = 12")
  time_panel!(fig[1, 2], d, "ssh_barrier_errors", 64; title=L"\text{SSH chains},\ \delta = 2^{-6}", ylabel=false)
  if isfile(joinpath(d, "flat_emission_lattice.tsv"))
    lat = load_table("flat_emission_lattice"; dir=d); pr = load_table("flat_emission_predicted"; dir=d)
    par = load_table("flat_conv_params"; dir=d)
    ax = Axis(fig[2, 1]; xlabel=L"X", ylabel="chain amplitude",
              title=@sprintf("flat band, emission at T = %g", par["Tem"][1]))
    lines!(ax, lat["X"], lat["prescribed"]; color=styles[2].color, label="prescribed data")
    lines!(ax, lat["X"], lat["dressed"]; color=styles[3].color, linestyle=:dash, label="band-adapted data")
    lines!(ax, pr["X"], pr["predicted"]; color=:black, linestyle=:dot, label="emitted packet (predicted)")
    xlims!(ax, -24, 24); ylims!(ax, 0, 1.75maximum(lat["prescribed"]))
    axislegend(ax; position=:ct, labelsize=9, patchsize=(12, 6), framevisible=false)
  end
  time_panel!(fig[2, 2], d, "flat_conv_errors", 64; title=L"\text{flat band},\ \delta = 2^{-6}", ylabel=false)
  Legend(fig[3, 1:2], legend_items...; orientation=:horizontal, nbanks=3, tellheight=true, tellwidth=false)
  rowgap!(fig.layout, 4)
  save(joinpath(figdir, "numerics_chains.pdf"), fig); println("wrote numerics_chains.pdf")
end

# ---- Figure 2: Kekulé vortex (Section 4.3) ----
let dconv = outdir("data_kekule_A2_conv"), dzm = outdir("data_kekule_A2_zm"), dsc = outdir("data_kekule_A2")
  fig = Figure(size=(textwidth, 3.6inch), figure_padding=(2, 8, 2, 2))
  top = fig[1, 1] = GridLayout()
  bot = fig[2, 1] = GridLayout()
  kstyles = vcat(styles[1:2], [(col="c1p3", color=Makie.wong_colors()[4], marker=:circle, open=false, ls=:solid)], styles[3:4])
  delta_panel!(top[1, 1], dconv, "kekule_conv_errors", [8, 16, 32, 64], 9.0; title="scattering, T = 9", cols=kstyles,
               refs=[("c1p1", 1), ("c3", 2), ("c1p3", 3)])
  time_panel!(top[1, 2], dzm, "kekule_zm_errors", 64; title=L"\text{zero mode},\ \delta = 2^{-6}", ylabel=false, guides=false)
  if isfile(joinpath(dzm, "kekule_zm_gamma_profile.tsv"))
    pf = load_table("kekule_zm_gamma_profile"; dir=dzm)
    ax = Axis(top[1, 3]; xlabel=L"|X|", ylabel=L"\Gamma\ \text{amplitude}", title=L"\Gamma\ \text{admixture},\ T = 9")
    lines!(ax, pf["R"], pf["gamma_lattice"]; color=styles[3].color, label="lattice")
    lines!(ax, pf["R"], pf["gamma_predicted"]; color=:black, linestyle=:dot, label="predicted")
    xlims!(ax, 0, 5)
    axislegend(ax; position=:rt, labelsize=9, patchsize=(12, 6), framevisible=false)
  end
  if isfile(joinpath(dsc, "kekule_scatter_x1.tsv"))
    x1 = load_table("kekule_scatter_x1"; dir=dsc)["X1"]; x2 = load_table("kekule_scatter_x2"; dir=dsc)["X2"]
    win1, win2 = findall(x -> -12 ≤ x ≤ 12, x1), findall(x -> -9 ≤ x ≤ 9, x2)
    snaps = [load_matrix(@sprintf("kekule_scatter_adapted_T%02d_dirac_full", T); dir=dsc) for T in (0, 3, 6, 9)]
    cmax = maximum(maximum(s[win1, win2]) for s in snaps)
    for (j, (T, S)) in enumerate(zip((0, 3, 6, 9), snaps))
      ax = Axis(bot[1, j]; aspect=DataAspect(), title=L"T = %$T", xlabel=L"X_1", ylabel=j == 1 ? L"X_2" : "",
                yticklabelsvisible=j == 1, xticks=[-10, 0, 10], yticks=[-5, 0, 5])
      heatmap!(ax, x1[win1], x2[win2], S[win1, win2]; colormap=:magma, colorrange=(0, cmax))
      scatter!(ax, [0.0], [0.0]; marker=:xcross, color=:white, markersize=5)
    end
  end
  Legend(fig[3, 1], vcat(legend_items[1][1:2], [elem3(kstyles[3])], legend_items[1][3:4]),
         vcat(legend_items[2][1:2], ["prescribed data, p = 3"], legend_items[2][3:4]);
         orientation=:horizontal, nbanks=2, tellheight=true, tellwidth=false)
  rowgap!(fig.layout, 4)
  save(joinpath(figdir, "numerics_kekule.pdf"), fig); println("wrote numerics_kekule.pdf")
end

# ---- Figure 3: plasma interface (Section 4.4) ----
let d = outdir("data_interface_kz0.4")
  fig = Figure(size=(textwidth, 3.7inch), figure_padding=(2, 8, 2, 2))
  if isfile(joinpath(d, "plasma_interface_x.tsv"))
    # interface X₁ = 0 drawn horizontally: X₂ on the horizontal axis
    x = load_table("plasma_interface_x"; dir=d)["X"]
    win1, win2 = findall(v -> -4 ≤ v ≤ 4, x), findall(v -> -12 ≤ v ≤ 12, x)
    snaps = [load_matrix(@sprintf("plasma_interface_T%02d_full", T); dir=d) for T in (0, 20)]
    cmax = maximum(maximum(s[win1, win2]) for s in snaps)
    for (j, (T, S)) in enumerate(zip((0, 20), snaps))
      ax = Axis(fig[1, j]; aspect=DataAspect(), title=L"T = %$T", xlabel=L"X_2", ylabel=j == 1 ? L"X_1" : "",
                yticklabelsvisible=j == 1, xticks=[-10, -5, 0, 5, 10], yticks=[-3, 0, 3])
      heatmap!(ax, x[win2], x[win1], permutedims(S[win1, win2]); colormap=:magma, colorrange=(0, cmax))
      hlines!(ax, [0.0]; color=:white, linestyle=:dash, linewidth=0.6)
    end
  end
  delta_panel!(fig[2, 1], d, "plasma_interface_errors", [16, 32, 64, 128, 256], 20.0; title="interface, T = 20")
  time_panel!(fig[2, 2], d, "plasma_interface_errors", 64; title=L"\text{interface},\ \delta = 2^{-6}", ylabel=false)
  Legend(fig[3, 1:2], legend_items...; orientation=:horizontal, nbanks=3, tellheight=true, tellwidth=false)
  rowgap!(fig.layout, 4)
  save(joinpath(figdir, "numerics_plasma_interface.pdf"), fig); println("wrote numerics_plasma_interface.pdf")
end
