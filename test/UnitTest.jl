include("ModelTraining.jl")
include("HCPUtils.jl")
include("ElasticConstants.jl")
include("ElasticFD.jl")

using Main.HCPUtils
using Main.ElasticConstants
using Main.ElasticFD

function morse_potential(r; D=0.1698, α=1.7054, r_0=2.7931)
    return D * (1. -  exp(- α * (r - r_0))) ^ 2 - D
end

morse_pair_potential = SimplePairPotential(morse_potential,
                                           30, # Zinc
                                           30, # Zinc
                                           12.0u"Å";
                                           energy_unit=u"eV",
                                           length_unit=u"Å")

relaxed_cell, _ = HCPUtils.relax_cell!(bulk(:Zn).cell.cell_vectors, morse_pair_potential;
                                       element=:Zn,
                                       tol_virial=1e-6u"Å")

relaxed_cell_vectors, relaxed_cell_vectors_u = HCPUtils.relaxed_cell_vectors(relaxed_cell)

cell_vectors_relaxed = relaxed_cell_vectors
basis = HCPUtils.hcp_basis_cart(cell_vectors_relaxed)
neighbour_vecs = HCPUtils.neighbor_vectors(cell_vectors_relaxed, basis; rcut=12., nmax=3)

C11, C12, C13, C33, C44, C66 =
    ElasticConstants.C_ij(morse_potential, neighbour_vecs, cell_vectors_relaxed; natoms=2)
d = LinRange(-5e-5, 5e-5, 3)
C11_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_x_uniaxial, (1,1);
                                   cell_vectors_unitful=relaxed_cell_vectors_u,
                                   sign=-1.0, degree=1)

# --- Born / Rose (operator) elastic constants on the relaxed cell ---
C11_b, C12_b, C13_b, C33_b, C44_b, C66_b =
    ElasticConstants.C_ij(morse_potential, neighbour_vecs, cell_vectors_relaxed; natoms=2)

# --- FD settings ---
d = LinRange(-5e-5, 5e-5, 3)  # your choice
cellU = relaxed_cell_vectors_u

# --- FD elastic constants (stress-slope) ---
C11_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_x_uniaxial, (1,1);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

C12_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_x_uniaxial, (2,2);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# Under x-uniaxial strain, σzz slope corresponds to C13 (since εxx=δ, others 0)
C13_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_x_uniaxial, (3,3);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# C33 from z-uniaxial would be ideal, but you don't have apply_z_uniaxial.
# For hexagonal symmetry you can also do y-uniaxial and read σzz -> C13 (consistency check):
C13_fd_y = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_y_uniaxial, (3,3);
                                     cell_vectors_unitful=cellU, sign=-1.0, degree=1)

C33_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_z_uniaxial, (3,3);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# C66 from xy shear: σxy vs γ
C66_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_xy_shear, (1,2);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# C44 from xz shear: σxz vs γ
C44_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_xz_shear, (1,3);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# Optional: C11 - C12 via orthorhombic xy (good diagnostic)
C11mC12_fd = ElasticFD.fd_constant_GPa(morse_pair_potential, d, ElasticFD.apply_xy_orthorhombic, (1,1);
                                       cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# --- Print comparison table ---
println("\n=== Elastic constants comparison (GPa) ===")
println("C11: Born = $(round(C11_b, digits=4))                            | FD = $(round(C11_fd, digits=4))")
println("C12: Born = $(round(C12_b, digits=4))                             | FD = $(round(C12_fd, digits=4))")
println("C13: Born = $(round(C13_b, digits=4))                             | FD(x-uniaxial σzz) = $(round(C13_fd, digits=4))   | FD(y-uniaxial σzz) = $(round(C13_fd_y, digits=4))")
println("C33: Born = $(round(C33_b, digits=4))                            | FD(z-uniaxial σzz) = $(round(C33_fd, digits=4))")
println("C44: Born = $(round(C44_b, digits=4))                             | FD(xz shear) = $(round(C44_fd, digits=4))")
println("C66: Born = $(round(C66_b, digits=4))                             | FD(xy shear) = $(round(C66_fd, digits=4))")
println("Diag: (C11-C12) FD via orthorhombic = $(round(C11mC12_fd, digits=4))   | Born (C11-C12) = $(round(C11_b - C12_b, digits=4))")

Δ(a, b) = a - b
Δpct(a, b) = 100 * (a - b) / b

println("\n=== Elastic constants comparison (GPa) ===")

println("C11: Born = $(round(C11_b, digits=4))                            | FD = $(round(C11_fd, digits=4))" *
        "   | Δ = $(round(Δ(C11_b, C11_fd), digits=4)) ($(round(Δpct(C11_b, C11_fd), digits=3))%)")

println("C12: Born = $(round(C12_b, digits=4))                             | FD = $(round(C12_fd, digits=4))" *
        "   | Δ = $(round(Δ(C12_b, C12_fd), digits=4)) ($(round(Δpct(C12_b, C12_fd), digits=3))%)")

println("C13: Born = $(round(C13_b, digits=4))                             | FD(x) = $(round(C13_fd, digits=4))" *
        "   | Δ = $(round(Δ(C13_b, C13_fd), digits=4)) ($(round(Δpct(C13_b, C13_fd), digits=3))%)" *
        "   | FD(y) = $(round(C13_fd_y, digits=4))")

println("C33: Born = $(round(C33_b, digits=4))                            | FD = $(round(C33_fd, digits=4))" *
        "   | Δ = $(round(Δ(C33_b, C33_fd), digits=4)) ($(round(Δpct(C33_b, C33_fd), digits=3))%)")

println("C44: Born = $(round(C44_b, digits=4))                             | FD = $(round(C44_fd, digits=4))" *
        "   | Δ = $(round(Δ(C44_b, C44_fd), digits=4)) ($(round(Δpct(C44_b, C44_fd), digits=3))%)")

println("C66: Born = $(round(C66_b, digits=4))                             | FD = $(round(C66_fd, digits=4))" *
        "   | Δ = $(round(Δ(C66_b, C66_fd), digits=4)) ($(round(Δpct(C66_b, C66_fd), digits=3))%)")

println("Diag: (C11-C12) FD = $(round(C11mC12_fd, digits=4))   | Born = $(round(C11_b - C12_b, digits=4))" *
        "   | Δ = $(round(Δ(C11_b - C12_b, C11mC12_fd), digits=4))")

###################################################################################################################

function build_basis(r; N=N)
    powers = collect(0:N)
    r_vec = collect(r)
    T = eltype(r_vec)
    n = length(r_vec)

    X = ones(T, n, length(powers))
    for (i, N) in enumerate(powers)
        X[:, i] .= r_vec .^ N
    end
    return X
end

function calculate_model_E(r; x=OLS_solution)
    # ensure scalar r
    rr = r isa AbstractVector ? r[1] : r

    # explicit polynomial (AD-safe, allocation-free)
    return x[1] + x[2]*rr + x[3]*rr^2
end

model = SimplePairPotential(calculate_model_E,
                            30, # Zinc
                            30, # Zinc
                            3.0u"Å";
                            energy_unit=u"eV",
                            length_unit=u"Å")

relaxed_cell, _ = HCPUtils.relax_cell!(bulk(:Zn).cell.cell_vectors, model;
                                       element=:Zn,
                                       tol_virial=1e-6u"Å")

relaxed_cell_vectors, relaxed_cell_vectors_u = HCPUtils.relaxed_cell_vectors(relaxed_cell)

cell_vectors_relaxed = relaxed_cell_vectors
basis = HCPUtils.hcp_basis_cart(cell_vectors_relaxed)
neighbour_vecs = HCPUtils.neighbor_vectors(cell_vectors_relaxed, basis; rcut=3., nmax=3)

C11, C12, C13, C33, C44, C66 =
    ElasticConstants.C_ij(calculate_model_E, neighbour_vecs, cell_vectors_relaxed; natoms=2)
d = LinRange(-5e-5, 5e-5, 3)
C11_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_x_uniaxial, (1,1);
                                   cell_vectors_unitful=relaxed_cell_vectors_u,
                                   sign=-1.0, degree=1)

# --- Born / Rose (operator) elastic constants on the relaxed cell ---
C11_b, C12_b, C13_b, C33_b, C44_b, C66_b =
    ElasticConstants.C_ij(calculate_model_E, neighbour_vecs, cell_vectors_relaxed; natoms=2)

# --- FD settings ---
d = LinRange(-5e-5, 5e-5, 3)  # your choice
cellU = relaxed_cell_vectors_u

# --- FD elastic constants (stress-slope) ---
C11_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_x_uniaxial, (1,1);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

C12_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_x_uniaxial, (2,2);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# Under x-uniaxial strain, σzz slope corresponds to C13 (since εxx=δ, others 0)
C13_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_x_uniaxial, (3,3);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# C33 from z-uniaxial would be ideal, but you don't have apply_z_uniaxial.
# For hexagonal symmetry you can also do y-uniaxial and read σzz -> C13 (consistency check):
C13_fd_y = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_y_uniaxial, (3,3);
                                     cell_vectors_unitful=cellU, sign=-1.0, degree=1)

C33_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_z_uniaxial, (3,3);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# C66 from xy shear: σxy vs γ
C66_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_xy_shear, (1,2);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# C44 from xz shear: σxz vs γ
C44_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_xz_shear, (1,3);
                                   cell_vectors_unitful=cellU, sign=-1.0, degree=1)

# Optional: C11 - C12 via orthorhombic xy (good diagnostic)
C11mC12_fd = ElasticFD.fd_constant_GPa(model, d, ElasticFD.apply_xy_orthorhombic, (1,1);
                                       cell_vectors_unitful=cellU, sign=-1.0, degree=1)

L11, L12, L13, L33, L44 = ElasticConstants.poly_elastic_operators(N, neighbour_vecs, cell_vectors_relaxed; natoms=2)

C11 = L11 ⋅ OLS_solution
C12 = L12 ⋅ OLS_solution
C13 = L13 ⋅ OLS_solution
C33 = L33 ⋅ OLS_solution
C44 = L44 ⋅ OLS_solution
C66 = 0.5 * (C11 - C12)

# ============================
# Replace your entire printing section with this
# ============================

Δ(a, b) = a - b
Δpct(a, b) = 100 * (a - b) / b

# ---- Collect results into Dicts for consistent printing ----
born = Dict(
    :C11 => C11_b, :C12 => C12_b, :C13 => C13_b,
    :C33 => C33_b, :C44 => C44_b, :C66 => C66_b
)

op = Dict(
    :C11 => C11, :C12 => C12, :C13 => C13,
    :C33 => C33, :C44 => C44, :C66 => C66
)

fd = Dict(
    :C11 => C11_fd, :C12 => C12_fd, :C13 => C13_fd,
    :C33 => C33_fd, :C44 => C44_fd, :C66 => C66_fd
)

# Extra FD diagnostic (not part of main 6, but useful)
diag_fd  = C11mC12_fd
diag_sum = born[:C11] - born[:C12]
diag_op  = op[:C11]   - op[:C12]

# ---- Pretty printer for one row ----
function print_row(name::Symbol; width_name=4, w=12)
    o = op[name]
    b = born[name]
    f = fd[name]

    # format helpers
    fmt(v; dig=4) = lpad(string(round(v, digits=dig)), w)
    fmtd(v; dig=4) = lpad(string(round(v, digits=dig)), w)
    fmtp(v; dig=3) = lpad(string(round(v, digits=dig)) * "%", 8)

    println(string(name), ":  ",
        "Op = ", fmt(o), " | ",
        "Sum = ", fmt(b), " | ",
        "FD = ", fmt(f),
        "   ||  ",
        "Op-Sum ", fmtd(Δ(o,b)), " (", fmtp(Δpct(o,b)), ")",
        " | Op-FD ", fmtd(Δ(o,f)), " (", fmtp(Δpct(o,f)), ")",
        " | Sum-FD ", fmtd(Δ(b,f)), " (", fmtp(Δpct(b,f)), ")"
    )
end

println("\n=== Elastic constants comparison (GPa): Operator vs Sum vs FD ===")
println("(Δ% is relative to the second quantity in each difference)")

for k in (:C11, :C12, :C13, :C33, :C44, :C66)
    print_row(k)
end

# ---- Show the C13 symmetry check you were doing (x- vs y-uniaxial) ----
println("\nC13 symmetry check:")
println("  FD(x-uniaxial σzz) = $(round(C13_fd, digits=6))   | FD(y-uniaxial σzz) = $(round(C13_fd_y, digits=6))" *
        "   | Δ = $(round(Δ(C13_fd, C13_fd_y), digits=6))")

# ---- Diagnostic: C11 - C12 from orthorhombic ----
println("\nDiag: (C11 - C12)")
println("  Op  = $(round(diag_op,  digits=6))   | Sum = $(round(diag_sum, digits=6))   | FD(orth) = $(round(diag_fd, digits=6))" *
        "   ||  Op-FD = $(round(Δ(diag_op, diag_fd), digits=6))   | Sum-FD = $(round(Δ(diag_sum, diag_fd), digits=6))")
