module CoupledSSH
# Two coupled SSH chains, Section SM2.1 (sec:ssh_two).
#
# Symbol (eq:a_jj, eq:a_coupled_SSH), K = 0:
#   a_jj = (-1)^{j-1} E I₂ + α_j(X) [0  e^{ivξ/2}-e^{-ivξ/2}; e^{-ivξ/2}-e^{ivξ/2}  0] + δ M_j(X),
#   a_12 = δ β(X).
# With v = 2 the Weyl quantization lives on the lattice x_n = n, the hopping between
# neighbouring sites being evaluated at the bond midpoint:
#   (Hψ)₁(x) ∋ α(δ(x+½)) ψ₂(x+1) - α(δ(x-½)) ψ₂(x-1),
#   (Hψ)₂(x) ∋ α(δ(x-½)) ψ₁(x-1) - α(δ(x+½)) ψ₁(x+1).
# Orbitals per site: (chain 1: 1,2 | chain 2: 3,4); sector 1 ↔ E, sector 2 ↔ -E.

using LinearAlgebra, SparseArrays
using ..BandReduction

export SSHParams, default_params, lattice_hamiltonian, lattice_sites, MacroSolution,
       macro_solution, reconstruct, reduced_closures, to_lattice, LatticeBuilder, add_ssh_chain!,
       add_onsite_coupling!, assemble

Base.@kwdef struct SSHParams
  E::Float64 = 1.0
  v::Float64 = 2.0
  α₁::Function = X -> 1.0 + 0.3exp(-(X - 2)^2/4)
  α₂::Function = X -> 0.8 - 0.2exp(-(X + 1)^2/2)
  M₁::Function = X -> 0.5σ3 + 0.3exp(-X^2/4)σ1
  M₂::Function = X -> -0.4σ3 + 0.2exp(-(X - 1)^2/2) * (σ0 + σ1)
  β::Function  = X -> (0.5 + 0.5exp(-X^2/8)) * ComplexF64[1 0.5im; 0.3 -0.8]
  # Initial macroscopic data φ₀ = (φ̃₀₁, φ̃₀₂) on the two sectors
  φ₀₁::Function = X -> exp(-(X + 1)^2/2) * ComplexF64[1, 0.5im]
  φ₀₂::Function = X -> exp(-(X - 1)^2/2) * ComplexF64[0.3, 1]
end

default_params() = SSHParams()

"Lattice positions x_n = n for n = -Ns/2 : Ns/2-1, covering the macroscopic period [-L, L)."
function lattice_sites(δ::Real, L::Real)
  Ns = round(Int, 2L/δ)
  isapprox(Ns*δ, 2L) || throw(ArgumentError("2L/δ must be an integer"))
  return collect(-Ns÷2 : Ns÷2 - 1)
end

"Sparse-matrix triplet accumulator with periodic site indexing, `norb` orbitals per site."
struct LatticeBuilder
  Ns::Int
  norb::Int
  I::Vector{Int}
  J::Vector{Int}
  V::Vector{ComplexF64}
end
LatticeBuilder(Ns, norb) = LatticeBuilder(Ns, norb, Int[], Int[], ComplexF64[])
site_index(b::LatticeBuilder, i, o) = (mod1(i, b.Ns) - 1)*b.norb + o
function add!(b::LatticeBuilder, i, o1, j, o2, v)
  push!(b.I, site_index(b, i, o1)); push!(b.J, site_index(b, j, o2)); push!(b.V, v)
end
function assemble(b::LatticeBuilder)
  H = sparse(b.I, b.J, b.V, b.norb*b.Ns, b.norb*b.Ns)
  @assert norm(H - H', Inf) < 1e-13
  return H
end

"""
Adds one SSH chain on orbitals (a, b): on-site energy E + δM(δx), and the Weyl-quantized hopping
α(X)(e^{iξ} - e^{-iξ}) of eq:a_jj with v = 2, whose coefficient sits at the bond midpoint.
"""
function add_ssh_chain!(b::LatticeBuilder, x, δ, (oa, ob), E, α, M)
  for i in eachindex(x)
    Mx = M(δ*x[i])
    for (o1, k1) in ((oa, 1), (ob, 2)), (o2, k2) in ((oa, 1), (ob, 2))
      add!(b, i, o1, i, o2, δ*Mx[k1, k2] + (o1 == o2 ? E : 0))
    end
    t = α(δ*(x[i] + 1/2))
    add!(b, i, oa, i+1, ob,  t); add!(b, i+1, ob, i, oa,  t)
    add!(b, i, ob, i+1, oa, -t); add!(b, i+1, oa, i, ob, -t)
  end
end

"Adds the on-site coupling δc(δx) from orbitals `rows` to orbitals `cols`, plus its adjoint."
function add_onsite_coupling!(b::LatticeBuilder, x, δ, rows, cols, c)
  for i in eachindex(x)
    C = δ * c(δ*x[i])
    for (k1, o1) in enumerate(rows), (k2, o2) in enumerate(cols)
      add!(b, i, o1, i, o2, C[k1, k2])
      add!(b, i, o2, i, o1, conj(C[k1, k2]))
    end
  end
end

function lattice_hamiltonian(p::SSHParams, δ::Real, L::Real)
  p.v == 2 || throw(ArgumentError("lattice construction assumes v = 2 (unit lattice spacing)"))
  x = lattice_sites(δ, L)
  b = LatticeBuilder(length(x), 4)
  add_ssh_chain!(b, x, δ, (1, 2),  p.E, p.α₁, p.M₁)
  add_ssh_chain!(b, x, δ, (3, 4), -p.E, p.α₂, p.M₂)
  add_onsite_coupling!(b, x, δ, (1, 2), (3, 4), p.β)
  return assemble(b)
end

"""
Macroscopic building blocks, independent of δ, at slow time T.
`adapted = false`: prescribed data (eq:Schrodinger_p_2); `adapted = true`: band-adapted
data of def:single, i.e. the same recursion with φ_in^{j}(0) = 0 for j ≥ 1.
"""
struct MacroSolution
  g::MacroGrid
  T::Float64
  E::Float64
  φ̃⁰::NTuple{2, Vector{ComplexF64}}
  φ̃¹::NTuple{2, Vector{ComplexF64}}
  φ̃²::NTuple{2, Vector{ComplexF64}}
  β::Matrix{ComplexF64}      # multiplication by β(X) on 2-component fields
end

"Macroscopic solutions at the slow times Ts (a scalar T returns a single MacroSolution)."
function macro_solution(p::SSHParams, g::MacroGrid, Ts::AbstractVector; adapted::Bool=false)
  H01 = -p.v * kron(weyl_first_order(g, p.α₁), σ2) + field_operator(g, p.M₁)
  H02 = -p.v * kron(weyl_first_order(g, p.α₂), σ2) + field_operator(g, p.M₂)
  B  = field_operator(g, p.β)
  Bs = Matrix(B')
  φ01, φ02 = sample_field(g, p.φ₀₁), sample_field(g, p.φ₀₂)
  Z = zeros(ComplexF64, 2g.N, 2g.N)
  n = 2g.N

  # (D_T + H01) φ̃¹₁ = -ββ* φ̃⁰₁, φ̃¹₁(0) = βφ̃₀₂   ⇔  i∂_T(φ̃⁰₁, φ̃¹₁) = [H01 0; ββ* H01](φ̃⁰₁, φ̃¹₁)
  # (D_T + H02) φ̃¹₂ = -β*β φ̃⁰₂, φ̃¹₂(0) = β*φ̃₀₁
  u1s = propagate([H01 Z; B*Bs H01], vcat(φ01, adapted ? zero(φ01) : B*φ02), Ts)
  u2s = propagate([H02 Z; Bs*B H02], vcat(φ02, adapted ? zero(φ02) : Bs*φ01), Ts)
  return map(zip(Ts, u1s, u2s)) do (T, u1, u2)
    φ̃⁰ = (u1[1:n], u2[1:n])
    φ̃¹ = (u1[n+1:end], u2[n+1:end])
    # φ̃²₁ = (-β*H01 + H02β*)φ̃⁰₁ + β*φ̃¹₁,  φ̃²₂ = (-βH02 + H01β)φ̃⁰₂ + βφ̃¹₂
    φ̃² = ((H02*Bs - Bs*H01)*φ̃⁰[1] + Bs*φ̃¹[1],
          (H01*B - B*H02)*φ̃⁰[2] + B*φ̃¹[2])
    MacroSolution(g, T, p.E, φ̃⁰, φ̃¹, φ̃², B)
  end
end
macro_solution(p::SSHParams, g::MacroGrid, T::Real; kwargs...) = macro_solution(p, g, [T]; kwargs...)[1]

"""
Four-component sector profiles φ₁, φ₂ (each a 4×N matrix) truncated at order `order` ∈ {0,1,2}.
Order 1 corresponds to the p = 1 construction (rem:p_equals_one: no φ_in^1 term).
"""
function sector_profiles(m::MacroSolution, δ::Real, order::Int)
  E, N = m.E, m.g.N
  r(u) = reshape(copy(u), 2, N)   # copy: the profiles below are updated in place
  z = zeros(ComplexF64, 2, N)
  Bs = Matrix(m.β')
  top1, bot1 = r(m.φ̃⁰[1]), copy(z)
  top2, bot2 = copy(z), r(m.φ̃⁰[2])
  if order ≥ 1
    bot1 .+= δ/(2E) .* r(Bs*m.φ̃⁰[1])
    top2 .-= δ/(2E) .* r(m.β*m.φ̃⁰[2])
  end
  if order ≥ 2
    top1 .+= δ/(2E) .* r(m.φ̃¹[1])
    bot1 .+= δ^2/(4E^2) .* r(m.φ̃²[1])
    top2 .+= δ^2/(4E^2) .* r(m.φ̃²[2])
    bot2 .-= δ/(2E) .* r(m.φ̃¹[2])
  end
  return vcat(top1, bot1), vcat(top2, bot2)
end

"""
Matrix-free closures of the macroscopic model on the grid g, for Constructions.ReducedModel:
H(i, u) = Op^w(b_i)u on 4-component fields (component fastest), with
  b₀ = [-vα₁(X)ζσ₂ + M₁(X)  β(X); β(X)*  -vα₂(X)ζσ₂ + M₂(X)],   b₁ = 0,
  b₂ = (v³/24) diag(α₁(X)ζ³σ₂, α₂(X)ζ³σ₂)
(Taylor expansion of the hopping symbol -2α sin(vξ/2)σ₂, odd in ξ; b₃ = 0, b₄ ∝ ζ⁵ is not
implemented), P(ℓ, u), ash(ℓ, u) (eq:ssh_ash) and E = (E, -E).
"""
function reduced_closures(p::SSHParams, g::MacroGrid)
  N = g.N
  α1, α2 = p.α₁.(g.X), p.α₂.(g.X)
  M1, M2 = p.M₁.(g.X), p.M₂.(g.X)
  Bx = p.β.(g.X)
  pmul(Ms, F) = reduce(hcat, (Ms[j] * F[:, j] for j in 1:N))     # pointwise 2×2 products
  function H0(u)
    U = reshape(u, 4, N)
    c1, c2 = U[1:2, :], U[3:4, :]
    top = -p.v .* (σ2 * apply_weyl(g, α1, c1)) .+ pmul(M1, c1) .+ pmul(Bx, c2)
    bot = -p.v .* (σ2 * apply_weyl(g, α2, c2)) .+ pmul(M2, c2) .+ pmul(adjoint.(Bx), c1)
    return vec(vcat(top, bot))
  end
  function H2(u)
    U = reshape(u, 4, N)
    c = p.v^3 / 24
    return vec(vcat(c .* (σ2 * apply_weyl3(g, α1, U[1:2, :])), c .* (σ2 * apply_weyl3(g, α2, U[3:4, :]))))
  end
  H(i, u) = i == 0 ? H0(u) : i == 1 ? zero(u) : i == 2 ? H2(u) : i == 3 ? zero(u) :
            error("b_$i is not implemented for the coupled SSH chains")
  mask(rows) = (u -> (U = copy(reshape(u, 4, N)); U[setdiff(1:4, rows), :] .= 0; vec(U)))
  P1, P2 = mask(1:2), mask(3:4)
  P(ℓ, u) = ℓ == 1 ? P1(u) : P2(u)
  ash(ℓ, u) = ℓ == 1 ? -P2(u) ./ (2p.E) : P1(u) ./ (2p.E)        # eq:ssh_ash
  return (H=H, P=P, ash=ash, E=[p.E, -p.E])
end

"Lattice wave function √δ U(δx_n) of an n-component macroscopic field U (fast phases included; n = length(U)/N)."
function to_lattice(g::MacroGrid, U::AbstractVector, δ::Real)
  Ns = length(lattice_sites(δ, g.L))
  return sqrt(δ) .* vec(interpolate_equispaced(g, U, length(U) ÷ g.N, Ns))
end

"""
Microscopic reconstruction ψ(t, x_n) = δ^{1/2}[e^{-iEt}φ₁ + e^{iEt}φ₂](δt, δx_n), as a vector
in the lattice ordering of `lattice_hamiltonian`.
"""
function reconstruct(m::MacroSolution, δ::Real, order::Int)
  φ1, φ2 = sector_profiles(m, δ, order)
  x = lattice_sites(δ, m.g.L)
  t = m.T / δ
  f = exp(-im*m.E*t) .* φ1 .+ exp(im*m.E*t) .* φ2
  return sqrt(δ) .* vec(interpolate_field(m.g, vec(f), 4, δ .* x))
end

end
