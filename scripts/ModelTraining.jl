using AtomsCalculatorsUtilities.PairPotentials, Unitful
using LinearAlgebra, Random, Statistics, StaticArrays
using AtomsBuilder, AtomsCalculators, AtomsBase;
using AtomsCalculators: potential_energy, forces, virial;
using AtomsBase: FlexibleSystem, FastSystem, position;
using POPSRegression

function morse_potential(r; D=0.1698, α=1.7054, r_0=2.7931)
    return D * (1. -  exp(- α * (r - r_0))) ^ 2 - D
end

function d_morse_potential(r; D=0.170, α=1.705, r_0=2.793)
    return 2. * D * (α * exp(-α * (r - r_0))) * (1. - exp(-α * (r - r_0)))
end

morse_pair_potential = SimplePairPotential(morse_potential,
                                           30, # Zinc
                                           30, # Zinc
                                           12.0u"Å";
                                           energy_unit=u"eV",
                                           length_unit=u"Å")


r_ijs = LinRange(2.0, 3.0, 200)
Es = morse_potential.(r_ijs)
Fs = d_morse_potential.(r_ijs)
training_data = vcat(Es, Fs)
N=2
function build_basis_E(r; N=N)
    powers = collect(0:N)
    order = length(powers)
    r_vec = collect(r)  # Convert range to vector if needed
    n = length(r_vec)
    X = ones(n, order)
    for (i, N) in enumerate(powers)
        X[:, i] = r_vec .^ (N)
    end
    return X
end

function build_basis_F(r; N=N)
    powers = collect(0:N)
    order = length(powers)
    r_vec = collect(r)  # Convert range to vector if needed
    n = length(r_vec)
    X = ones(n, order)
    for (i, N) in enumerate(powers)
        X[:, i] = N .* r_vec .^ (N - 1)
    end
    return X
end

training_design_matrix = vcat(build_basis_E(r_ijs), build_basis_F(r_ijs))

OLS_solution = (training_design_matrix' * training_design_matrix) \ (training_design_matrix' * training_data)
Γ = I(size(training_design_matrix,2)) .* 1.
pointwise_corrections = corrections(training_design_matrix, training_data, Γ; leverage_percentile=0.0, lambda=1.)

for i=1:size(pointwise_corrections, 1)
    pointwise_corrections[i,:] .+= OLS_solution
end