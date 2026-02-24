include("ModelTraining.jl")
include("HCPUtils.jl")
include("ElasticConstants.jl")
include("ElasticFD.jl")

using Main.HCPUtils
using Main.ElasticConstants
using Main.ElasticFD
using OSQP
using SparseArrays
using CairoMakie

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
L11, L12, L13, L33, L44 = ElasticConstants.poly_elastic_operators(N, neighbour_vecs, cell_vectors_relaxed; natoms=2)
relaxed_cell, _ = HCPUtils.relax_cell!(bulk(:Zn).cell.cell_vectors, model;
                                       element=:Zn,
                                       tol_virial=1e-6u"Å")



function constrained_OLS(X_train, Y_train, constraint_matrix, constraint_value)
    constrained_pops_parameters = zeros(length(Y_train), size(X_train, 2))
    H = X_train' * X_train
    b = -X_train' * Y_train
    A_full = constraint_matrix
    l_full = [constraint_value]
    u_full = [constraint_value]
    model = OSQP.Model()
    OSQP.setup!(model; P=sparse(H), q=b, A=sparse(A_full), l=l_full, u=u_full, 
                alpha=0.5, verbose=true, max_iter=5000, check_termination=1000)
    results = OSQP.solve!(model)
    return results.x
end

function constrained_pops(X_train, Y_train, constraint_matrix, constraint_value)
    constrained_pops_parameters = zeros(length(Y_train), size(X_train, 2))
    H = X_train' * X_train
    b = -X_train' * Y_train
    for i=1:length(Y_train)
        A_full = vcat(constraint_matrix, X_train[i,:]')
        l_full = [constraint_value, Y_train[i]]
        u_full = [constraint_value, Y_train[i]]
        model = OSQP.Model()
        OSQP.setup!(model; P=sparse(H), q=b, A=sparse(A_full), l=l_full, u=u_full, 
                    alpha=0.5, verbose=true, max_iter=5000, check_termination=1000)
        results = OSQP.solve!(model)
        constrained_pops_parameters[i,:] = results.x
    end
    return constrained_pops_parameters
end

function construct_pair_potential(c)
    function calculate_model_E(r; x=c)
        # ensure scalar r
        rr = r isa AbstractVector ? r[1] : r

        # explicit polynomial (AD-safe, allocation-free)
        return x[1] + x[2]*rr + x[3]*rr^2
    end
    potential = SimplePairPotential(calculate_model_E,
                                    30, # Zinc
                                    30, # Zinc
                                    3.0u"Å";
                                    energy_unit=u"eV",
                                    length_unit=u"Å")
    return potential
end
model = SimplePairPotential(morse_potential,
                            30, # Zinc
                            30, # Zinc
                            12.0u"Å";
                            energy_unit=u"eV",
                            length_unit=u"Å")
relaxed_cell_vectors, relaxed_cell_vectors_u = HCPUtils.relaxed_cell_vectors(relaxed_cell)

cell_vectors_relaxed = relaxed_cell_vectors
basis = HCPUtils.hcp_basis_cart(cell_vectors_relaxed)
neighbour_vecs = HCPUtils.neighbor_vectors(cell_vectors_relaxed, basis; rcut=3., nmax=3)
C11_morse, C12_morse, C13_morse, C33_morse, C44_morse, C66_morse =
    ElasticConstants.C_ij(morse_potential, neighbour_vecs, cell_vectors_relaxed; natoms=2)

constrained_pops_parameters = constrained_pops(training_design_matrix, training_data, L11', C11_morse)
constrained_OLS_solution = constrained_OLS(training_design_matrix, training_data, L11', C11_morse)

constrained_C11_ensemble = []
constrained_C12_ensemble = []
constrained_C44_ensemble = []
unconstrained_C11_ensemble = []
unconstrained_C12_ensemble = []
unconstrained_C44_ensemble = []

for i=1:size(constrained_pops_parameters,1)
    push!(constrained_C11_ensemble, (L11' * constrained_pops_parameters[i,:])[1])
    push!(constrained_C12_ensemble, (L12' * constrained_pops_parameters[i,:])[1])
    push!(constrained_C44_ensemble, (L44' * constrained_pops_parameters[i,:])[1])
    push!(unconstrained_C11_ensemble, (L11' * pointwise_corrections[i,:])[1])
    push!(unconstrained_C12_ensemble, (L12' * pointwise_corrections[i,:])[1])
    push!(unconstrained_C44_ensemble, (L44' * pointwise_corrections[i,:])[1])
    println((L44' * constrained_pops_parameters[i,:])[1])
end
C11_OLS = L11' * OLS_solution
C12_OLS = L12' * OLS_solution
C44_OLS = L44' * OLS_solution
constrained_C11_OLS = L11' * constrained_OLS_solution
constrained_C12_OLS = L12' * constrained_OLS_solution
constrained_C44_OLS = L44' * constrained_OLS_solution

f = Figure(size=(600, 800), fontsize=22)
ax1 = Axis(f[1,1], ylabel="C11 (GPa)", xticks=(1:2, ["Unconstrained", "Constrained"]), title="Comparison of predicted C11 values")
target = scatter!(ax1, 1:2, [C11_morse], marker=:diamond, color=:red, label="Target")
global_OLS = scatter!(ax1, 1:2, [C11_OLS, constrained_C11_OLS], marker=:star5, color=:blue, label="OLS Solutions")
uerrors = errorbars!(ax1, [1], [C11_OLS], [C11_OLS-minimum(unconstrained_C11_ensemble)[1]], [maximum(unconstrained_C11_ensemble)[1]-C11_OLS], whiskerwidth=5, color=:gray, label="Errors")
cerrors = errorbars!(ax1, [2], [constrained_C11_OLS], [constrained_C11_OLS-minimum(constrained_C11_ensemble)[1]], [maximum(constrained_C11_ensemble)[1]-constrained_C11_OLS], whiskerwidth=5, color=:gray)
axislegend(ax1, position=:rt)
ax2 = Axis(f[2,1], ylabel="C12 (GPa)", xticks=(1:2, ["Unconstrained", "Constrained"]), title="Comparison of predicted C12 values")
target = scatter!(ax2, 1:2, [C12_morse], marker=:diamond, color=:red, label="Target")
global_OLS = scatter!(ax2, 1:2, [C12_OLS, constrained_C12_OLS], marker=:star5, color=:blue, label="OLS Solutions")
uerrors = errorbars!(ax2, [1], [C12_OLS], [C12_OLS-minimum(unconstrained_C12_ensemble)[1]], [maximum(unconstrained_C12_ensemble)[1]-C12_OLS], whiskerwidth=5, color=:gray, label="Errors")
cerrors = errorbars!(ax2, [2], [constrained_C12_OLS], [constrained_C12_OLS-minimum(constrained_C12_ensemble)[1]], [maximum(constrained_C12_ensemble)[1]-constrained_C12_OLS], whiskerwidth=5, color=:gray)
axislegend(ax2, position=:rt)
ax3 = Axis(f[3,1], ylabel="C44 (GPa)", xticks=(1:2, ["Unconstrained", "Constrained"]), title="Comparison of predicted C44 values")
target = scatter!(ax3, 1:2, [C44_morse], marker=:diamond, color=:red, label="Target")
global_OLS = scatter!(ax3, 1:2, [C44_OLS, constrained_C44_OLS], marker=:star5, color=:blue, label="OLS Solutions")
uerrors = errorbars!(ax3, [1], [C44_OLS], [C44_OLS-minimum(unconstrained_C44_ensemble)[1]], [maximum(unconstrained_C44_ensemble)[1]-C44_OLS], whiskerwidth=5, color=:gray, label="Errors")
cerrors = errorbars!(ax3, [2], [constrained_C44_OLS], [constrained_C44_OLS-minimum(constrained_C44_ensemble)[1]], [maximum(constrained_C44_ensemble)[1]-constrained_C44_OLS], whiskerwidth=5, color=:gray)
axislegend(ax3, position=:rt)
save("AtomicSims/ManualCode/Constrained_C11_with_others.png", f)
test_r_ijs = LinRange(1.8, 3.1, 200)
Es = morse_potential.(test_r_ijs)
OLS_test = calculate_model_E.(test_r_ijs)
pops_Es = []
cpops_Es= []
test_training_design_matrix = build_basis(test_r_ijs)
for i=1:size(pointwise_corrections, 1)
    push!(pops_Es, test_training_design_matrix * pointwise_corrections[i,:])
    push!(cpops_Es, test_training_design_matrix * constrained_pops_parameters[i,:])
end
c_pops_min = vec(minimum(hcat(cpops_Es...), dims=2))
c_pops_max = vec(maximum(hcat(cpops_Es...), dims=2))
pops_min = vec(minimum(hcat(pops_Es...), dims=2))
pops_max = vec(maximum(hcat(pops_Es...), dims=2))

f = Figure(size=(1000, 1000), fontsize=28)
ax1 = Axis(f[1,1], xlabel="r (Å)", ylabel="E (eV)", title="Unconstrained Model with POPS")
pops = fill_between!(ax1, test_r_ijs, pops_min, pops_max, alpha=0.1, color=:gray, label="POPS Ensemble Bounds")
pops_curves   = lines!(ax1, test_r_ijs, pops_Es[1], color=(:yellow, 0.2), label="POPS Delta Forest")
for i=1:length(pops_Es[2:end])
    lines!(ax1, test_r_ijs, pops_Es[i], color=(:yellow, 0.2))
end
model_plot = scatter!(ax1, test_r_ijs, OLS_test, label="Model Test Predictions")
training_plot = scatter!(ax1, test_r_ijs, morse_potential.(test_r_ijs), label="Test Data")
axislegend(ax1, position=:rt)
# Legend(f[1,2], [model_plot, pops, training_plot, ground_truth_plot], ["Model Test Predictions", "POPS Ensemble Range", "Test Data", "Ground Truth"])
ax2 = Axis(f[2,1], xlabel="r (Å)", ylabel="E (eV)", title="Constrained Model with C-POPS")
cpops = fill_between!(ax2, test_r_ijs, c_pops_min, c_pops_max, alpha=0.1, color=:gray, label="C-POPS Ensemble Bounds")
pops_curves   = lines!(ax2, test_r_ijs, cpops_Es[1], color=(:yellow, 0.2), label="C-POPS Delta Forest")
for i=1:length(cpops_Es[2:end])
    lines!(ax2, test_r_ijs, cpops_Es[i], color=(:yellow, 0.2))
end
model_plot = scatter!(ax2, test_r_ijs, test_training_design_matrix * constrained_OLS_solution, label="Constrained Model Test Predictions")
training_plot = scatter!(ax2, test_r_ijs, morse_potential.(test_r_ijs), label="Test Data")
# Legend(f[2,2], [model_plot, cpops, training_plot, ground_truth_plot], ["Constrained Model Test Predictions", "Constrained POPS Ensemble Range", "Test Data", "Ground Truth"])
axislegend(ax2, position=:rt)
save("AtomicSims/ManualCode/Constrained_POPS_curves.png",f)