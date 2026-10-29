module Kekule
# Graphene with Kekulé-O modulation, Section SM3 (sec:kekule), t₁ = 1, a = 1, K = 0.
#
# Tight-binding model. A sites r, B sites r + a_j, a₁ = (0,1), a₂ = (-√3/2,-1/2), a₃ = (√3/2,-1/2),
#   (Hψ)_A(r) = Σ_j t_{r,j} ψ_B(r + a_j),   t_{r,j} = 1 + 2δ Re[Δ(δ(r + a_j/2)) e^{iG·(r - a_j)}],
# G = (4π/(3√3), 0). With ψ_A(r) = δ Σ_n e^{inG·r} φ_{A,n}(δr) and ψ_B(s) = δ Σ_n e^{inG·s} φ_{B,n}(δs)
# (n = 0, -1, +1 ↔ components 1, 2, 3 of each sublattice), this is Op^w of eq:fullsymbol
# (Δ at the bond midpoint by the Weyl rule).
#
# Macroscopic side: b_j (j = 0, 1, 2) are generated from the Taylor coefficients of
# ε_n(δζ) = Σ_j e^{inG·a_j} e^{iδζ·a_j}, and the construction eq:def_phout–eq:def_phin is run
# generically up to p = 3 with numerically computed projections.

using LinearAlgebra, SparseArrays, FFTW, KrylovKit

export KekuleParams, KekuleModel, RectGrid, HoneycombTorus, lattice_hamiltonian, field_norm,
       sector_states, reconstruct_fields, to_lattice, from_lattice, upper_branch_data, resum_seeds,
       micro_evolve, projected_symbol

const a_vec = ([0.0, 1.0], [-√3/2, -1/2], [√3/2, -1/2])
const G = [4π/(3√3), 0.0]

Base.@kwdef struct KekuleParams
  Δ::Function = (X1, X2) -> 0.4 + 0.3*(1 + 0.6im)*exp(-(X1^2 + X2^2)/2)
  # data in Ran P₀ = span(A₋₁, A₊₁, B₋₁, B₊₁) (components 2, 3, 5, 6)
  v::Vector{ComplexF64} = ComplexF64[1, 0.5im, 0.4, -0.3]
  env::Function = (X1, X2) -> exp(-((X1 + 1)^2 + X2^2)/2) * cis(X1 + 0.5X2)
end

########################################
# Symbols                              #
########################################

# Polynomial in (ζ₁, ζ₂): Dict((m₁, m₂) => coefficient)
const Poly = Dict{Tuple{Int,Int}, ComplexF64}

"Degree-k Taylor coefficient of ζ ↦ ε_n(δζ): Σ_j e^{inG·a_j} (iζ·a_j)^k / k!."
function eps_taylor(n::Int, k::Int)
  p = Poly()
  for a in a_vec
    ph = cis(n * dot(G, a)) * im^k / factorial(k)
    for m in 0:k
      c = ph * binomial(k, m) * a[1]^m * a[2]^(k - m)
      abs(c) > 1e-15 && (p[(m, k - m)] = get(p, (m, k - m), 0) + c)
    end
  end
  filter!(kv -> abs(kv[2]) > 1e-14, p)
  return p
end

"A term of a 6×6 matrix symbol: entry (row, col) = f(X) · poly(ζ), f ∈ (:one, :Δ, :Δc)."
struct Term
  row::Int
  col::Int
  f::Symbol
  poly::Poly
end
adjoint_f(f) = f == :Δ ? :Δc : f == :Δc ? :Δ : :one

"Terms of A_k (k ≥ 0), the δ^k coefficient of A(X, δζ; δ) = A⁰(δζ) + δA¹(X, δζ)."
function A_terms(k::Int)
  ts = Term[]
  for (i, n) in enumerate((0, -1, 1))
    p = eps_taylor(n, k); isempty(p) || push!(ts, Term(i, i, :one, p))
  end
  if k ≥ 1   # A¹ entries (eq:fullsymbol), with ε^{(k-1)}
    for (r, c, f, n) in ((1, 2, :Δ, 1), (1, 3, :Δc, -1), (2, 1, :Δc, 1),
                         (2, 3, :Δ, 0), (3, 1, :Δ, -1), (3, 2, :Δc, 0))
      p = eps_taylor(n, k - 1); isempty(p) || push!(ts, Term(r, c, f, p))
    end
  end
  return ts
end

"Terms of b_j = [0 A_{j+1}; A_{j+1}* 0]."
function b_terms(j::Int)
  ts = Term[]
  for t in A_terms(j + 1)
    push!(ts, Term(t.row, 3 + t.col, t.f, t.poly))
    push!(ts, Term(3 + t.col, t.row, adjoint_f(t.f), Poly(k => conj(v) for (k, v) in t.poly)))
  end
  return ts
end

"Value of the symbol b_j at (Δ, ζ) as a 6×6 matrix (for checks against eq:A1–eq:A3)."
function projected_symbol(j::Int, Δ::Number, ζ1::Real, ζ2::Real)
  M = zeros(ComplexF64, 6, 6)
  for t in b_terms(j)
    fv = t.f == :one ? 1 : t.f == :Δ ? Δ : conj(Δ)
    M[t.row, t.col] += fv * sum(c * ζ1^m[1] * ζ2^m[2] for (m, c) in t.poly)
  end
  return M
end

struct KekuleModel
  p::KekuleParams
  a0::Matrix{ComplexF64}
  E::Vector{Float64}
  P::Vector{Matrix{ComplexF64}}
  b::Vector{Vector{Term}}          # b₀, b₁, b₂
end

function KekuleModel(p::KekuleParams)
  A0 = zeros(ComplexF64, 3, 3)
  for t in A_terms(0); A0[t.row, t.col] += t.poly[(0, 0)]; end
  a0 = [zeros(3, 3) A0; A0' zeros(3, 3)]
  F = eigen(Hermitian(a0))
  Es = Float64[]; Ps = Matrix{ComplexF64}[]
  for (i, λ) in enumerate(F.values)
    k = findfirst(E -> abs(E - λ) < 1e-8, Es)
    if k === nothing
      push!(Es, λ); push!(Ps, F.vectors[:, i] * F.vectors[:, i]')
    else
      Ps[k] += F.vectors[:, i] * F.vectors[:, i]'
    end
  end
  return KekuleModel(p, a0, Es, Ps, [b_terms(j) for j in 0:2])
end

ash(m::KekuleModel, ℓ) = sum(m.P[k] / (m.E[k] - m.E[ℓ]) for k in eachindex(m.E) if k != ℓ)

########################################
# Macroscopic grid and Weyl operators  #
########################################

struct RectGrid
  L::NTuple{2, Float64}      # domain [-L₁, L₁) × [-L₂, L₂)
  N::NTuple{2, Int}
  x::NTuple{2, Vector{Float64}}
  k::NTuple{2, Vector{Float64}}
  K1::Matrix{Float64}
  K2::Matrix{Float64}
  Δ::Matrix{ComplexF64}
  plan
end

function RectGrid(m::KekuleModel, L::NTuple{2, <:Real}, N::NTuple{2, Int})
  all(isodd, N) || throw(ArgumentError("use odd numbers of points"))
  x = ntuple(d -> collect(-L[d] .+ (0:N[d]-1) .* (2L[d]/N[d])), 2)
  k = ntuple(d -> (π/L[d]) .* fftfreq(N[d], N[d]), 2)
  K1, K2 = k[1] .* ones(1, N[2]), ones(N[1]) .* k[2]'
  Δ = m.p.Δ.(x[1] .* ones(1, N[2]), ones(N[1]) .* x[2]')
  plan = plan_fft(zeros(ComplexF64, 6, N...), (2, 3); flags=FFTW.MEASURE)
  return RectGrid(Float64.(L), N, x, k, K1, K2, Δ, plan)
end

field_norm(g::RectGrid, u) = norm(u) * sqrt(4g.L[1]*g.L[2]/prod(g.N))
pointwise(A::AbstractMatrix, u::AbstractVector) = vec(A * reshape(u, 6, :))

"""
Op^w(b_j) u, using Op^w(f ζ^α) = 2^{-|α|} Σ_{β≤α} C(α,β) D^β f D^{α-β} (f depends on X only).
"""
function apply_b(m::KekuleModel, g::RectGrid, j::Int, u::AbstractVector)
  U = reshape(u, 6, g.N...)
  Û = g.plan * U
  kpow(α) = reshape(g.K1 .^ α[1] .* g.K2 .^ α[2], 1, g.N...)
  cacheV = Dict{Tuple{Int,Int}, Array{ComplexF64,3}}()          # D^α u in physical space
  cacheF = Dict{Tuple{Symbol,Int,Int}, Array{ComplexF64,3}}()   # FFT of f D^α u
  V(α) = get!(() -> g.plan \ (kpow(α) .* Û), cacheV, α)
  F(f, α) = get!(cacheF, (f, α...)) do
    fX = reshape(f == :Δ ? g.Δ : conj.(g.Δ), 1, g.N...)
    g.plan * (fX .* V(α))
  end
  R̂ = zeros(ComplexF64, 6, g.N...)
  for t in m.b[j + 1], ((m1, m2), c) in t.poly
    if t.f == :one
      R̂[t.row, :, :] .+= c .* (g.K1 .^ m1 .* g.K2 .^ m2) .* Û[t.col, :, :]
    else
      for i in 0:m1, k in 0:m2
        w = c * binomial(m1, i) * binomial(m2, k) / 2^(m1 + m2)
        R̂[t.row, :, :] .+= w .* (g.K1 .^ i .* g.K2 .^ k) .* F(t.f, (m1 - i, m2 - k))[t.col, :, :]
      end
    end
  end
  return vec(g.plan \ R̂)
end

########################################
# Construction of Sec. 2, p ≤ 3        #
########################################

# Per-sector state Y_ℓ = (φ⁰_ℓ, φ_in^{1,ℓ}, φ_in^{2,ℓ}); sectors are coupled only through
# initial data, so each is evolved separately. Every quantity below is a linear function of
# Y_ℓ, so D_T Q(Y) = Q(D_T Y) with D_T Y = -i∂_T Y = -gen(Y).

struct Ctx
  m::KekuleModel
  g::RectGrid
  ℓ::Int
  n::Int
  ash::Matrix{ComplexF64}
end
comp(c::Ctx, Y, j) = view(Y, j*c.n+1:(j+1)*c.n)
H(c::Ctx, i, u) = apply_b(c.m, c.g, i, u)
Pℓ(c::Ctx, u) = pointwise(c.m.P[c.ℓ], u)

"φ^j_ℓ(Y); j = 0 is the state component, j ≥ 1 is φ_in^j + φ_out^j."
phi(c::Ctx, Y, j) = j == 0 ? Vector(comp(c, Y, 0)) : comp(c, Y, j) .+ phout(c, Y, j)

"eq:def_phout: φ_out^{j,ℓ} = -a♯_ℓ (D_T φ^{j-1}_ℓ + Σ_{i<j} H_i φ^{j-1-i}_ℓ)."
function phout(c::Ctx, Y, j)
  dY = -gen(c, Y, j - 1)
  s = phi(c, dY, j - 1)
  for i in 0:j-1
    s .+= H(c, i, phi(c, Y, j - 1 - i))
  end
  return -pointwise(c.ash, s)
end

"i∂_T Y restricted to stages ≤ upto (eq:def_phin): i∂_T φ_in^j = H_{0ℓ}φ_in^j + P_ℓ(H₀φ_out^j + Σ_{1≤i≤j} H_iφ^{j-i})."
function gen(c::Ctx, Y, upto)
  out = zeros(ComplexF64, length(Y))
  for j in 0:upto
    x = Pℓ(c, H(c, 0, Pℓ(c, Vector(comp(c, Y, j)))))
    if j ≥ 1
      s = H(c, 0, phout(c, Y, j))
      for i in 1:j
        s .+= H(c, i, phi(c, Y, j - i))
      end
      x .+= Pℓ(c, s)
    end
    comp(c, out, j) .= x
  end
  return out
end

"""
Evolves the construction with data φ₀ at the slow times Ts. Returns, for each sector ℓ and each
time, the state Y_ℓ(T) and the context needed to evaluate φ_out. `adapted = true` gives def:single.
"""
function sector_states(m::KekuleModel, g::RectGrid, φ₀::AbstractVector, Ts::AbstractVector; adapted=false, tol=1e-10)
  n = length(φ₀)
  ctxs = [Ctx(m, g, ℓ, n, ash(m, ℓ)) for ℓ in eachindex(m.E)]
  Y0 = [vcat(pointwise(m.P[ℓ], φ₀), zeros(ComplexF64, 2n)) for ℓ in eachindex(m.E)]
  if !adapted   # φ_in^{j,ℓ}(0) = -P_ℓ Σ_ℓ' φ_out^{j,ℓ'}(0), j = 1, 2
    for j in 1:2
      tot = sum(phout(ctxs[ℓ′], Y0[ℓ′], j) for ℓ′ in eachindex(m.E))
      for ℓ in eachindex(m.E)
        comp(ctxs[ℓ], Y0[ℓ], j) .= -pointwise(m.P[ℓ], tot)
      end
    end
  end
  states = map(eachindex(m.E)) do ℓ
    us = Vector{Vector{ComplexF64}}(undef, length(Ts))
    Y, Tprev = Y0[ℓ], 0.0
    for (i, T) in enumerate(Ts)
      if T > Tprev && norm(Y) > 0
        Y, info = exponentiate(y -> gen(ctxs[ℓ], y, 2), -im*(T - Tprev), Y; tol=tol, krylovdim=40)
        info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
      end
      us[i], Tprev = copy(Y), T
    end
    us
  end
  return ctxs, states
end

"""
Sector profiles φ_ℓ truncated at order p (p = 1: φ⁰ + δφ_out¹; p ≥ 2 adds δφ_in¹, δ²φ_out², …;
φ_in^p ≡ 0), combined with the fast phases: U(T) = Σ_ℓ e^{-iE_ℓ T/δ} φ_ℓ.
"""
function reconstruct_fields(ctxs, states, k::Int, T::Real, δ::Real, p::Int)
  U = zeros(ComplexF64, ctxs[1].n)
  for (c, st) in zip(ctxs, states)
    Y = st[k]
    norm(Y) == 0 && continue
    φ = Vector(comp(c, Y, 0))
    for j in 1:p
      φ .+= δ^j .* phout(c, Y, j)
      j < p && (φ .+= δ^j .* comp(c, Y, j))
    end
    U .+= cis(-c.m.E[c.ℓ] * T/δ) .* φ
  end
  return U
end

########################################
# Honeycomb torus                      #
########################################

"""
A sites at (√3/2 c, 3/2 r) - (L₁, L₂)/δ with c + r even, 0 ≤ c < Nc, 0 ≤ r < Nr; B(c,r) = A(c,r) + a₁.
Periods (√3/2 Nc, 3/2 Nr) = (2L₁, 2L₂)/δ must be compatible with the Kekulé supercell.
"""
struct HoneycombTorus
  δ::Float64
  Nc::Int
  Nr::Int
  xA::Vector{Float64}   # A-site x coordinates of the columns c = 0:Nc-1
  yA::Vector{Float64}   # A-site y coordinates of the rows r = 0:Nr-1
end

function HoneycombTorus(g::RectGrid, δ::Real)
  Nc = round(Int, 2g.L[1]/δ / (√3/2)); Nr = round(Int, 2g.L[2]/δ / (3/2))
  isapprox(Nc*√3/2*δ, 2g.L[1]; rtol=1e-12) && isapprox(Nr*3/2*δ, 2g.L[2]; rtol=1e-12) ||
    throw(ArgumentError("torus periods must be multiples of the lattice periods"))
  iseven(Nc) && iseven(Nr) || throw(ArgumentError("need even Nc, Nr"))
  # Kekulé phases e^{inG·r} must be periodic: G₁ · √3/2 Nc ∈ 2πℤ
  isapprox(mod(G[1]*√3/2*Nc/(2π) + 0.5, 1) - 0.5, 0; atol=1e-9) ||
    throw(ArgumentError("torus not commensurate with the Kekulé supercell"))
  xA = √3/2 .* (0:Nc-1) .- g.L[1]/δ
  yA = 3/2 .* (0:Nr-1) .- g.L[2]/δ
  return HoneycombTorus(δ, Nc, Nr, xA, yA)
end

nsites(h::HoneycombTorus) = h.Nc * h.Nr ÷ 2
idx(h::HoneycombTorus, c, r) = (c′ = mod(c, h.Nc); r′ = mod(r, h.Nr); r′*(h.Nc ÷ 2) + c′ ÷ 2 + 1)

function lattice_hamiltonian(m::KekuleModel, h::HoneycombTorus)
  δ, nA = h.δ, nsites(h)
  I_, J_, V_ = Int[], Int[], Float64[]
  for r in 0:h.Nr-1, c in 0:h.Nc-1
    iseven(c + r) || continue
    ra = [h.xA[c+1], h.yA[r+1]]
    iA = idx(h, c, r)
    for (a, (dc, dr)) in zip(a_vec, ((0, 0), (-1, -1), (1, -1)))
      mid = δ .* (ra .+ a ./ 2)
      t = 1 + 2δ * real(m.p.Δ(mid...) * cis(dot(G, ra .- a)))
      iB = nA + idx(h, c + dc, r + dr)
      push!(I_, iA); push!(J_, iB); push!(V_, t)
      push!(I_, iB); push!(J_, iA); push!(V_, t)
    end
  end
  return sparse(I_, J_, V_, 2nA, 2nA)
end

"Separable trigonometric interpolation of an N₁×N₂ field to the points xq × yq."
function interp2(g::RectGrid, F::AbstractMatrix, xq, yq)
  F̂ = fft(F) ./ prod(g.N)
  E1 = cis.((xq .- g.x[1][1]) .* g.k[1]')
  E2 = cis.((yq .- g.x[2][1]) .* g.k[2]')
  return E1 * F̂ * transpose(E2)
end

"""
Lattice wave function ψ = δ Σ_n e^{inG·r} U_{s,n}(δr) for a 6-component macroscopic field U
(already including the fast phases), ordered as in `lattice_hamiltonian`.
"""
function to_lattice(g::RectGrid, h::HoneycombTorus, U::AbstractVector)
  δ = h.δ
  U6 = reshape(U, 6, g.N...)
  ψ = zeros(ComplexF64, 2nsites(h))
  for (s, yoff) in ((0, 0.0), (1, 1.0))        # sublattice A, B (B = A + a₁)
    acc = zeros(ComplexF64, h.Nc, h.Nr)
    for (i, n) in enumerate((0, -1, 1))
      V = interp2(g, U6[3s + i, :, :], δ .* h.xA, δ .* (h.yA .+ yoff))
      acc .+= cis.(n * G[1] .* h.xA) .* V      # G ∥ e₁, and the B offset a₁ ⊥ G
    end
    for r in 0:h.Nr-1, c in 0:h.Nc-1
      iseven(c + r) && (ψ[s*nsites(h) + idx(h, c, r)] = δ * acc[c+1, r+1])
    end
  end
  return ψ
end

"""
Inverse of `to_lattice` for band-limited fields: recovers the 6-component macroscopic field U
(fast phases included) from a lattice function. Each sublattice is Fourier transformed on the
Nc × Nr grid; the folded component n occupies the window of lattice momenta around nG, whose
coefficients are exactly the macroscopic Fourier coefficients (the torus periods match), up
to the factor δ and the factor 1/2 of the parity mask (whose alias lies at (Nc/2, Nr/2)).
"""
function from_lattice(g::RectGrid, h::HoneycombTorus, ψ::AbstractVector)
  δ, nA = h.δ, nsites(h)
  pG = round(Int, G[1] * √3/2 * h.Nc / (2π))                 # nG ↔ lattice index shift n pG
  isapprox(pG, G[1] * √3/2 * h.Nc / (2π); atol=1e-9) || error("torus not commensurate with G")
  m1 = round.(Int, g.k[1] .* g.L[1] ./ π); m2 = round.(Int, g.k[2] .* g.L[2] ./ π)
  U = zeros(ComplexF64, 6, g.N...)
  for (s, yoff) in ((0, 0.0), (1, 1.0))
    F = zeros(ComplexF64, h.Nc, h.Nr)
    for r in 0:h.Nr-1, c in 0:h.Nc-1
      iseven(c + r) && (F[c+1, r+1] = ψ[s*nA + idx(h, c, r)])
    end
    F̂ = fft(F)
    for (i, n) in enumerate((0, -1, 1))
      ph = cis(n * G[1] * g.L[1] / δ) * 2prod(g.N) / (h.Nc * h.Nr * δ)
      Û = [F̂[mod(m1[a] + n*pG, h.Nc) + 1, mod(m2[b], h.Nr) + 1] * ph * cis(-g.k[2][b] * δ * yoff)
           for a in 1:g.N[1], b in 1:g.N[2]]
      U[3s + i, :, :] = ifft(Û)
    end
  end
  return vec(U)
end

"""
Data on one branch of the Dirac sector: the envelope `env` (N₁×N₂) times the vector v on
(A₂, A₃, B₂, B₃), projected mode by mode onto the positive-energy eigenspace of
P₀ b₀(Δ₀, ζ) P₀ (Δ frozen at its value Δ₀ at the launch point).
"""
function upper_branch_data(m::KekuleModel, g::RectGrid, env::AbstractMatrix, v::AbstractVector, Δ₀::Number)
  s0 = findfirst(E -> abs(E) < 1e-8, m.E)
  P0 = m.P[s0]
  v6 = ComplexF64[0, v[1], v[2], 0, v[3], v[4]]
  ĝ = fft(env)
  Ĉ = zeros(ComplexF64, 6, g.N...)
  for b in 1:g.N[2], a in 1:g.N[1]
    F = eigen(Hermitian(P0 * projected_symbol(0, Δ₀, g.k[1][a], g.k[2][b]) * P0))
    V = F.vectors[:, F.values .> 1e-9]
    Ĉ[:, a, b] = ĝ[a, b] .* (V * (V' * v6))
  end
  return vec(ifft(Ĉ, (2, 3)))
end

"""
Resummed seeds: the packets seeded in the sectors ℓ with φ⁰_ℓ = φ_in^{1,ℓ} = 0 (here the Γ-point
sectors E_±) evolve with H_{0ℓ} + δ(P_ℓH₁P_ℓ + Σ_ℓ), Σ_ℓ = -P_ℓH₀a♯_ℓH₀P_ℓ (ℍ₁ of rem:rH_expansion), instead of
H_{0ℓ} alone; for the Kekulé-O model this is δOp^w(∓¾|ζ|²) (eq:Hpeff). The change is
O(δ³T), within the accuracy of p = 3, and restores the O(δ) dynamics of the seeds, which would
only enter φ_in^{3,ℓ}. Returns new state vectors; `states` is not modified.
"""
function resum_seeds(ctxs, states, Ts::AbstractVector, δ::Real; tol=1e-10)
  out = [[copy(Y) for Y in st] for st in states]
  for (c, st) in zip(ctxs, states)
    Y0 = st[1]
    # seeded sectors: no data of their own (up to round-off), nonzero seed
    scale = maximum(norm(Vector(comp(c′, st′[1], j))) for (c′, st′) in zip(ctxs, states), j in 0:2)
    (norm(comp(c, Y0, 0)) < 1e-10scale && norm(comp(c, Y0, 1)) < 1e-10scale && norm(comp(c, Y0, 2)) > 1e-10scale) || continue
    Pc(u) = Pℓ(c, u)
    Heff(u) = (v = Pc(u); Pc(H(c, 0, v)) .+ δ .* (Pc(H(c, 1, v)) .- Pc(H(c, 0, pointwise(c.ash, H(c, 0, v))))))
    u, Tprev = Vector(comp(c, Y0, 2)), 0.0
    for (k, T) in enumerate(Ts)
      if T > Tprev
        u, info = exponentiate(Heff, -im*(T - Tprev), u; ishermitian=true, tol=tol, krylovdim=40)
        info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
      end
      comp(c, out[c.ℓ][k], 2) .= u
      Tprev = T
    end
  end
  return out
end

micro_evolve(H, ψ0, ts; tol=1e-11) = begin
  out = Vector{Vector{ComplexF64}}(undef, length(ts)); ψ, tprev = ComplexF64.(ψ0), 0.0
  for (i, t) in enumerate(ts)
    if t > tprev
      ψ, info = exponentiate(H, -im*(t - tprev), ψ; ishermitian=true, tol=tol, krylovdim=40)
      info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
    end
    out[i], tprev = copy(ψ), t
  end
  out
end

end
