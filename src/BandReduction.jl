module BandReduction
# Shared infrastructure for comparing microscopic (tight-binding / continuum) dynamics with
# the macroscopic band-reduced models of the paper.
#
# Conventions (Section 2 of the paper):
#   slow variables X = δx, T = δt, ζ = (ξ-K)/δ;  D = -i∂;  (D_T + H)φ = 0  ⇔  i∂_T φ = Hφ.
#   Weyl quantization: Op^w(f(X)ζ) = ½(f D + D f).
#   Macroscopic fields with n components on N grid points are stored as vectors of length nN,
#   component index fastest, so an operator A (space) ⊗ B (components) is kron(A, B).

using LinearAlgebra, SparseArrays, FFTW, KrylovKit

export σ0, σ1, σ2, σ3, MacroGrid, weyl_first_order, field_operator, sample_field,
       interpolate_field, interpolate_equispaced, apply_D, apply_weyl, apply_weyl3, propagate, evolve_micro

const σ0 = ComplexF64[1 0; 0 1]
const σ1 = ComplexF64[0 1; 1 0]
const σ2 = ComplexF64[0 -im; im 0]
const σ3 = ComplexF64[1 0; 0 -1]

########################################
# Periodic Fourier grid on [-L, L)     #
########################################

struct MacroGrid
  L::Float64
  N::Int
  X::Vector{Float64}
  k::Vector{Float64}          # angular wavenumbers of the FFT modes
  D::Matrix{ComplexF64}       # dense Fourier representation of D = -i d/dX (Hermitian)
end

function MacroGrid(L::Real, N::Int)
  isodd(N) || throw(ArgumentError("use an odd number of points so D has no Nyquist mode"))
  X = collect(-L .+ (0:N-1) .* (2L/N))
  k = (π/L) .* fftfreq(N, N)
  D = ifft(k .* fft(Matrix{ComplexF64}(I, N, N), 1), 1)
  return MacroGrid(L, N, X, k, Matrix(Hermitian((D + D')/2)))
end

"Op^w(α(X) ζ) = ½(α D + D α), as a dense N×N matrix."
weyl_first_order(g::MacroGrid, α::Function) = (Diagonal(α.(g.X)) * g.D + g.D * Diagonal(α.(g.X))) / 2

"Multiplication by the matrix-valued function f(X) (size n×m), as an (nN)×(mN) matrix."
function field_operator(g::MacroGrid, f::Function)
  n, m = size(f(g.X[1]))
  A = zeros(ComplexF64, n*g.N, m*g.N)
  for j in 1:g.N
    A[(j-1)*n .+ (1:n), (j-1)*m .+ (1:m)] = f(g.X[j])
  end
  return A
end

"Samples the vector-valued function f(X) on the grid, as a vector of length nN."
sample_field(g::MacroGrid, f::Function) = ComplexF64.(reduce(vcat, f.(g.X)))

"Trigonometric interpolation of an n-component grid field u (length nN) to the points Xq; returns n×length(Xq)."
function interpolate_field(g::MacroGrid, u::AbstractVector, n::Int, Xq::AbstractVector)
  û = fft(reshape(u, n, g.N), 2) ./ g.N
  E = exp.(im .* (Xq .- g.X[1]) .* transpose(g.k))
  return û * transpose(E)
end

"""
Exact trigonometric interpolation of an n-component grid field u (length nN) to the M
equispaced points X_j = -L + 2jL/M of the same period, by zero padding (or, if M < N, by zero
padding to a multiple of M ≥ N and subsampling). Returns an n×M matrix. Matrix-free
replacement of `interpolate_field` for lattice reconstructions (lattice sites X = δx_n).
"""
function interpolate_equispaced(g::MacroGrid, u::AbstractVector, n::Int, M::Int)
  û = fft(reshape(u, n, g.N), 2)
  r = cld(g.N, M); Mf = M*r
  h = (g.N - 1) ÷ 2
  v̂ = zeros(ComplexF64, n, Mf)
  v̂[:, 1:h+1] .= û[:, 1:h+1]                      # frequencies 0 … h
  v̂[:, Mf-h+1:Mf] .= û[:, g.N-h+1:g.N]            # frequencies -h … -1
  v = ifft(v̂, 2) .* (Mf / g.N)
  return v[:, 1:r:end]
end

"D = -i∂_X applied along the grid to each row of the n×N array F (spectral)."
apply_D(g::MacroGrid, F::AbstractMatrix) = ifft(transpose(g.k) .* fft(F, 2), 2)

"Op^w(α(X)ζ) F = ½(α DF + D(αF)), row by row, for α sampled on the grid (vector of length N)."
apply_weyl(g::MacroGrid, α::AbstractVector, F::AbstractMatrix) =
  (transpose(α) .* apply_D(g, F) .+ apply_D(g, transpose(α) .* F)) ./ 2

"Op^w(α(X)ζ³) F = ⅛(αD³ + 3DαD² + 3D²αD + D³α)F, row by row (Op^w(fζⁿ) = 2⁻ⁿΣ_k C(n,k) D^k f D^{n-k})."
function apply_weyl3(g::MacroGrid, α::AbstractVector, F::AbstractMatrix)
  a = transpose(α)
  D(G) = apply_D(g, G)
  F1 = D(F); F2 = D(F1); F3 = D(F2)
  return (a .* F3 .+ 3 .* D(a .* F2) .+ 3 .* D(D(a .* F1)) .+ D(D(D(a .* F)))) ./ 8
end

"""
u(T) = exp(-iTA) u₀ for a generator A that may be non-normal (block-triangular systems for the
inhomogeneous macroscopic equations). With a vector of increasing times, returns the states at
each time, stepping from one to the next.
"""
function propagate(A::AbstractMatrix, u₀::AbstractVector, Ts::AbstractVector; hermitian=false, tol=1e-12)
  us = Vector{Vector{ComplexF64}}(undef, length(Ts))
  u, Tprev = ComplexF64.(u₀), 0.0
  for (i, T) in enumerate(Ts)
    T ≥ Tprev || throw(ArgumentError("times must be nonnegative and increasing"))
    if T > Tprev
      u, info = exponentiate(A, -im * (T - Tprev), u; ishermitian=hermitian, tol=tol)
      info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
    end
    us[i], Tprev = copy(u), T
  end
  return us
end
propagate(A::AbstractMatrix, u₀::AbstractVector, T::Real; kwargs...) = propagate(A, u₀, [T]; kwargs...)[1]

########################################
# Microscopic propagation              #
########################################

"exp(-itH) ψ₀ for a sparse Hermitian H, via Lanczos; `t` may be a vector of increasing times."
evolve_micro(H::AbstractMatrix, ψ₀::AbstractVector, t; tol=1e-12) =
  propagate(H, ψ₀, t; hermitian=true, tol=tol)

end
