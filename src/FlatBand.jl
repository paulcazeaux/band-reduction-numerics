module FlatBand
# SSH chain coupled to a flat band, Section SM2.2 (sec:ssh_flat).
#
# Symbol: a = [a_11  δγ(X); δγ*(X)  0] ∈ ℂ^{3×3}, a_11 as in eq:a_jj, γ ∈ C_b^∞(ℝ; ℂ²).
# Orbitals per site: (chain: 1, 2 | flat: 3); sector 1 ↔ E (chain, 𝓛₁), sector 2 ↔ 0 (flat, 𝓛₀).
# Initial data φ₀ = (0, φ₀₀) on the flat band only.

using LinearAlgebra
using ..BandReduction, ..CoupledSSH
import ..CoupledSSH: lattice_hamiltonian, macro_solution, reconstruct, sector_profiles

export FlatParams, FlatMacroSolution, flat_closures

Base.@kwdef struct FlatParams
  E::Float64 = 1.0
  v::Float64 = 2.0
  α₁::Function = X -> 1.0 + 0.3exp(-(X - 2)^2/4)
  M₁::Function = X -> 0.5σ3 + 0.3exp(-X^2/4)σ1
  γ::Function  = X -> (0.6 + 0.4exp(-X^2/8)) * ComplexF64[1, 0.5im]
  φ₀₀::Function = X -> exp(-X^2/2) * (1 + 0.3im*X)
end

function lattice_hamiltonian(p::FlatParams, δ::Real, L::Real)
  p.v == 2 || throw(ArgumentError("lattice construction assumes v = 2 (unit lattice spacing)"))
  x = lattice_sites(δ, L)
  b = LatticeBuilder(length(x), 3)
  add_ssh_chain!(b, x, δ, (1, 2), p.E, p.α₁, p.M₁)
  add_onsite_coupling!(b, x, δ, (1, 2), (3,), X -> reshape(p.γ(X), 2, 1))
  return assemble(b)
end

"""
Matrix-free closures for Constructions.ReducedModel on 3-component fields (chain 1, 2 | flat 3):
b₀ = [-vα₁(X)ζσ₂ + M₁(X)  γ(X); γ(X)*  0], b₁ = 0 (odd hopping symbol), b₂ = (v³/24)α₁ζ³σ₂ on the
chain block (Taylor term of -2α₁ sin(vξ/2)σ₂), b₃ = 0, P₁ = chain, P₂ = flat,
a♯₁ = -P₂/E, a♯₂ = P₁/E (eq:flat_ash), E = (E, 0).
"""
function flat_closures(p::FlatParams, g::MacroGrid)
  N = g.N
  α1, M1, γx = p.α₁.(g.X), p.M₁.(g.X), p.γ.(g.X)
  function H0(u)
    U = reshape(u, 3, N)
    c, f = U[1:2, :], U[3, :]
    top = -p.v .* (σ2 * apply_weyl(g, α1, c)) .+ reduce(hcat, (M1[j] * c[:, j] .+ γx[j] .* f[j] for j in 1:N))
    bot = reshape([dot(γx[j], c[:, j]) for j in 1:N], 1, N)          # γ* c
    return vec(vcat(top, bot))
  end
  function H2(u)
    U = reshape(u, 3, N)
    return vec(vcat((p.v^3 / 24) .* (σ2 * apply_weyl3(g, α1, U[1:2, :])), zeros(ComplexF64, 1, N)))
  end
  H(i, u) = i == 0 ? H0(u) : i == 1 ? zero(u) : i == 2 ? H2(u) : i == 3 ? zero(u) :
            error("b_$i is not implemented for the flat-band model")
  mask(rows) = (u -> (U = copy(reshape(u, 3, N)); U[setdiff(1:3, rows), :] .= 0; vec(U)))
  P1, P2 = mask(1:2), mask(3:3)
  P(ℓ, u) = ℓ == 1 ? P1(u) : P2(u)
  ash(ℓ, u) = ℓ == 1 ? -P2(u) ./ p.E : P1(u) ./ p.E
  return (H=H, P=P, ash=ash, E=[p.E, 0.0])
end

struct FlatMacroSolution
  g::MacroGrid
  T::Float64
  E::Float64
  adapted::Bool
  φ₀₀::Vector{ComplexF64}      # flat-band datum, N
  γφ::Vector{ComplexF64}       # γφ₀₀, 2N
  H01γφ::Vector{ComplexF64}    # H₀₁[γφ₀₀], 2N
  w::Vector{ComplexF64}        # e^{-iT H₀₁}[γφ₀₀], 2N
  γ²::Vector{Float64}          # |γ|², N
  Γ::Matrix{ComplexF64}        # multiplication by γ(X), 2N × N
end

"""
Macroscopic solution of Sec. 3.2.3 at slow times Ts. With `adapted = true` the construction of
def:single is used instead: φ̌_in^{1,1}(0) = 0, so that no SSH packet is emitted (φ̌₁ ≡ 0).
"""
function macro_solution(p::FlatParams, g::MacroGrid, Ts::AbstractVector; adapted::Bool=false)
  H01 = -p.v * kron(weyl_first_order(g, p.α₁), σ2) + field_operator(g, p.M₁)
  Γ = field_operator(g, X -> reshape(p.γ(X), 2, 1))
  φ00 = sample_field(g, X -> [p.φ₀₀(X)])
  γφ = Γ * φ00
  ws = propagate(H01, γφ, Ts; hermitian=true)
  γ² = real(diag(Γ' * Γ))
  return [FlatMacroSolution(g, T, p.E, adapted, φ00, γφ, H01*γφ, w, γ², Γ) for (T, w) in zip(Ts, ws)]
end
macro_solution(p::FlatParams, g::MacroGrid, T::Real; kwargs...) = macro_solution(p, g, [T]; kwargs...)[1]

"""
Three-component profiles φ₁ (sector E) and φ₂ (sector 0), each 3×N, truncated at order ∈ {0,1,2}
(eq:ssh_flat_psi and the display after it). Order 1 is the p = 1 construction: φ⁰ + δφ_out^1.
"""
function sector_profiles(m::FlatMacroSolution, δ::Real, order::Int)
  E, N, T = m.E, m.g.N, m.T
  r(u) = reshape(copy(u), 2, N)
  chain1, flat1 = zeros(ComplexF64, 2, N), zeros(ComplexF64, 1, N)
  chain2, flat2 = zeros(ComplexF64, 2, N), reshape(copy(m.φ₀₀), 1, N)
  if order ≥ 1
    chain2 .-= δ/E .* r(m.γφ)                                   # φ_out^{1,2}
  end
  if order ≥ 2
    flat2 .+= reshape(δ*im*T/E .* m.γ² .* m.φ₀₀, 1, N)         # φ_in^{1,2}
    chain2 .+= δ^2/E^2 .* r(m.H01γφ .- im*T .* (kron(m.γ², [1, 1]) .* m.γφ))   # φ_out^{2,2}
    if !m.adapted
      chain1 .+= δ/E .* r(m.w)                                  # φ_in^{1,1}: emitted packet
      flat1  .+= reshape(δ^2/E^2 .* (m.Γ' * m.w), 1, N)         # φ_out^{2,1}
    end
  end
  return vcat(chain1, flat1), vcat(chain2, flat2)
end

"ψ(t, x_n) = δ^{1/2}[e^{-iEt}φ₁ + φ₂](δt, δx_n) on the lattice (eq:ssh_flat_psi)."
function reconstruct(m::FlatMacroSolution, δ::Real, order::Int)
  φ1, φ2 = sector_profiles(m, δ, order)
  x = lattice_sites(δ, m.g.L)
  f = exp(-im*m.E*m.T/δ) .* φ1 .+ φ2
  return sqrt(δ) .* vec(interpolate_field(m.g, vec(f), 3, δ .* x))
end

end
