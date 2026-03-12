import numpy as np
import pytest
from ase.build import bulk

from upet._models import get_versions_for_model
from upet._version import UPET_AVAILABLE_MODELS, UPET_UQ_SUPPORTED_MODELS
from upet.calculator import UPETCalculator


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_uncertainty_quantification(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    model, size = model_name.rsplit("-", 1)
    all_model_versions = get_versions_for_model(model, size)

    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")

    for version in all_model_versions:
        calc = UPETCalculator(
            model=model_name,
            version=version,
        )
        if f"{model_name}-v{version}" not in UPET_UQ_SUPPORTED_MODELS:
            msg = "Energy uncertainty and ensemble are not available "
            with pytest.raises(NotImplementedError, match=msg):
                calc.get_energy_uncertainty(atoms)
        else:
            energy_uncertainty = calc.get_energy_uncertainty(atoms)
            energy_ensemble = calc.get_energy_ensemble(atoms)

            atoms.calc = calc
            energy = atoms.get_potential_energy()

            assert np.allclose(np.mean(energy_ensemble), energy, atol=1e-6)
            assert np.allclose(energy_uncertainty, np.std(energy_ensemble), atol=3e-1)

            # getting uncertainty and ensemble without an `atoms` parameter
            energy_uncertainty_2 = calc.get_energy_uncertainty()
            energy_ensemble_2 = calc.get_energy_ensemble()
            assert np.allclose(energy_uncertainty, energy_uncertainty_2, atol=1e-6)
            assert np.allclose(energy_ensemble, energy_ensemble_2, atol=1e-6)


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_forces_uncertainty_quantification(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    model, size = model_name.rsplit("-", 1)
    all_model_versions = get_versions_for_model(model, size)

    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")

    for version in all_model_versions:
        calc = UPETCalculator(
            model=model_name,
            version=version,
        )
        if f"{model_name}-v{version}" not in UPET_UQ_SUPPORTED_MODELS:
            msg = "Forces/stress uncertainty and ensemble are not available "
            with pytest.raises(NotImplementedError, match=msg):
                calc.get_forces_uncertainty(atoms)
        else:
            forces_ensemble = calc.get_forces_ensemble(atoms)
            forces_uncertainty = calc.get_forces_uncertainty(atoms)

            atoms.calc = calc
            forces = atoms.get_forces()

            n_atoms = len(atoms)
            assert forces_ensemble.ndim == 3
            assert forces_ensemble.shape[:2] == (n_atoms, 3)
            assert forces_uncertainty.shape == (n_atoms, 3)

            # ensemble mean should match the conservative forces
            assert np.allclose(np.mean(forces_ensemble, axis=2), forces, atol=1e-4)
            # uncertainty should match the std of the ensemble
            assert np.allclose(
                forces_uncertainty, np.std(forces_ensemble, axis=2), atol=1e-6
            )

            # getting ensemble without an `atoms` parameter
            forces_ensemble_2 = calc.get_forces_ensemble()
            assert np.allclose(forces_ensemble, forces_ensemble_2, atol=1e-6)


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_stress_uncertainty_quantification(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    model, size = model_name.rsplit("-", 1)
    all_model_versions = get_versions_for_model(model, size)

    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")

    for version in all_model_versions:
        calc = UPETCalculator(
            model=model_name,
            version=version,
        )
        if f"{model_name}-v{version}" not in UPET_UQ_SUPPORTED_MODELS:
            msg = "Forces/stress uncertainty and ensemble are not available "
            with pytest.raises(NotImplementedError, match=msg):
                calc.get_stress_uncertainty(atoms)
        else:
            stress_ensemble = calc.get_stress_ensemble(atoms)
            stress_uncertainty = calc.get_stress_uncertainty(atoms)

            atoms.calc = calc
            stress = atoms.get_stress()

            assert stress_ensemble.ndim == 2
            assert stress_ensemble.shape[0] == 6
            assert stress_uncertainty.shape == (6,)

            # ensemble mean should match the conservative stress
            assert np.allclose(np.mean(stress_ensemble, axis=1), stress, atol=1e-4)
            # uncertainty should match the std of the ensemble
            assert np.allclose(
                stress_uncertainty, np.std(stress_ensemble, axis=1), atol=1e-6
            )

            # getting ensemble without an `atoms` parameter
            stress_ensemble_2 = calc.get_stress_ensemble()
            assert np.allclose(stress_ensemble, stress_ensemble_2, atol=1e-6)

            # non-Voigt (full 3x3) stress ensemble
            stress_ensemble_3x3 = calc.get_stress_ensemble(atoms, voigt=False)
            assert stress_ensemble_3x3.shape == (3, 3, stress_ensemble.shape[1])
            stress_uncertainty_3x3 = calc.get_stress_uncertainty(atoms, voigt=False)
            assert stress_uncertainty_3x3.shape == (3, 3)


def test_forces_stress_independent():
    """Test that forces and stress ensembles can be computed independently."""
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    calc = UPETCalculator(model="pet-mad-s", version="1.5.0")

    # Each should work independently without computing the other
    forces_ensemble = calc.get_forces_ensemble(atoms)
    assert forces_ensemble.ndim == 3
    assert forces_ensemble.shape[:2] == (len(atoms), 3)

    stress_ensemble = calc.get_stress_ensemble(atoms)
    assert stress_ensemble.ndim == 2
    assert stress_ensemble.shape[0] == 6


def test_forces_method_defaults():
    """Test that the default method depends on the non_conservative flag."""
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")

    # Conservative calculator defaults to method="conservative"
    calc_cons = UPETCalculator(model="pet-mad-s", version="1.5.0")
    forces_ensemble = calc_cons.get_forces_ensemble(atoms)
    assert forces_ensemble.ndim == 3
    assert forces_ensemble.shape[:2] == (len(atoms), 3)

    # method="conservative" works explicitly
    forces_ensemble_2 = calc_cons.get_forces_ensemble(atoms, method="conservative")
    assert np.allclose(forces_ensemble, forces_ensemble_2, atol=1e-6)

    # Non-conservative calculator: method="conservative" should raise
    calc_nc = UPETCalculator(model="pet-mad-s", version="1.5.0", non_conservative=True)
    with pytest.raises(ValueError, match="method='conservative' is not available"):
        calc_nc.get_forces_ensemble(atoms, method="conservative")

    # method="direct" requires non_conservative_forces_ensemble in model
    with pytest.raises(NotImplementedError, match="non_conservative_forces_ensemble"):
        calc_cons.get_forces_ensemble(atoms, method="direct")

    # Invalid method
    with pytest.raises(ValueError, match="Unknown method"):
        calc_cons.get_forces_ensemble(atoms, method="invalid")


def test_error_model_not_evaluated():
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    calc = UPETCalculator(
        model="pet-mad-s",
        version="1.0.2",
    )
    atoms.calc = calc

    message = "No `atoms` provided and no previously calculated atoms found."
    with pytest.raises(ValueError, match=message):
        calc.get_energy_uncertainty()
    with pytest.raises(ValueError, match=message):
        calc.get_energy_ensemble()
    with pytest.raises(ValueError, match=message):
        calc.get_forces_ensemble()
    with pytest.raises(ValueError, match=message):
        calc.get_stress_ensemble()
