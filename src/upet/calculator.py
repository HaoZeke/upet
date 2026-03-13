import warnings
from typing import Dict, List, Optional, Tuple, Union

import ase.calculators.calculator
import metatensor.torch as mts
import numpy as np
import torch
from ase import Atoms
from metatomic.torch import (
    ModelEvaluationOptions,
    ModelOutput,
    System,
    register_autograd_neighbors,
)
from metatomic.torch.ase_calculator import (
    MetatomicCalculator,
    SymmetrizedCalculator,
    _ase_to_torch_data,
    _compute_requested_neighbors,
    _full_3x3_to_voigt_6_stress,
)
from packaging.version import Version

from ._models import (
    _get_bandgap_model,
    get_pet_mad_dos,
    get_upet,
    parse_checkpoint_filename,
    upet_resolve_model,
)
from ._version import (
    PET_MAD_DOS_LATEST_STABLE_VERSION,
    UPET_AVAILABLE_MODELS,
    UPET_UQ_SUPPORTED_MODELS,
)
from .utils import (
    fermi_dirac_distribution,
    get_num_electrons,
)


STR_TO_DTYPE = {
    "float32": torch.float32,
    "float64": torch.float64,
}
DTYPE_TO_STR = {
    torch.float32: "float32",
    torch.float64: "float64",
}


class UPETCalculator(ase.calculators.calculator.Calculator):
    """
    ASE Calculator for universal MLIPs based on the PET architecture.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        version: Optional[str] = "latest",
        dtype: Optional[torch.dtype] = None,
        checkpoint_path: Optional[str] = None,
        variants: Optional[Dict[str, Optional[str]]] = None,
        rotational_average_order: Optional[int] = None,
        rotational_average_batch_size: Optional[int] = None,
        *,
        device: Optional[str] = None,
        non_conservative: bool = False,
        check_consistency: bool = False,
    ):
        """
        :param model: PET-MLIP model to use. Required when not using checkpoint_path.
            Can be one of the following:
            - "pet-mad-xs": PET-MAD-1.5 model (size "xs", materials and molecules,
                r2SCAN)
            - "pet-mad-s": PET-MAD-1.5 model (size "s", materials and molecules, r2SCAN)
            - "pet-omat-xs": PET-OMat model (size "xs", materials, PBE)
            - "pet-omat-s": PET-OMat model (size "s", materials, PBE)
            - "pet-omat-m": PET-OMat model (size "m", materials, PBE)
            - "pet-omat-l": PET-OMat model (size "l", materials, PBE)
            - "pet-omat-xl": PET-OMat model (size "xl", materials, PBE)
            - "pet-oam-l": PET-OAM model (size "l", materials,
                Materials-Project-consistent PBE)
            - "pet-oam-xl": PET-OAM model (size "xl", materials,
                Materials-Project-consistent PBE)
            - "pet-omatpes-l": PET-OMATPES model (size "l", materials, r2SCAN)
            - "pet-spice-s": PET-SPICE model (size "s", molecules, ωB97M-D3)
            - "pet-spice-l": PET-SPICE model (size "l", molecules, ωB97M-D3)
        :param version: version of the model to use. Defaults to the latest stable
            version.
            Deprecated model versions:
            - "pet-mad-s-v1.0.2": PET-MAD-1 model (size "s", materials and molecules,
                PBEsol)
            - "pet-omad-xs-v1.0.0": PET-OMAD model (size "xs", materials and molecules,
                PBEsol)
            - "pet-omad-s-v1.0.0": PET-OMAD model (size "s", materials and molecules,
                PBEsol)
            - "pet-omad-l-v0.1.0": PET-OMAD model (size "l", materials and molecules,
                PBEsol)
        :param dtype: dtype to use for the calculations. If `None`, we will use the
            default dtype.
        :param checkpoint_path: path to a checkpoint file to load the model from.
            If the filename follows standard naming (e.g., "pet-mad-s-v1.0.2.ckpt"),
            model/size/version are extracted automatically, and the `model`, `size`, and
            `version` parameters are ignored.
        :param variants: dictionary specifying which variant to use for each output.
            This option allows to choose the evaluation head when multiple variants
            are available for a given output. For example, if both ``energy/pbe`` and
            ``energy/r2scan`` variants are available for ``energy`` target, one can
            select which one to use by setting the ``variants`` parameter to
            ``{"energy": "r2scan"}``. If ``energy`` is set to a variant also the
            uncertainty and non-conservative outputs will be taken from this variant.
            If not provided, the default variant for each output will be used
            (for example: ``energy`` with no variant specification).
        dictionary mapping output names to a variant that should be
            used for the calculations (e.g. ``{"energy": "PBE"}``). If ``"energy"`` is
            set to a variant also the uncertainty and non-conservative outputs will be
            taken from this variant. This behaviour can be overriden by setting the
            corresponding keys explicitly to ``None`` or to another value (e.g.
            ``{"energy_uncertainty": "r2scan"}``).
        :param rotational_average_order: order of the Lebedev-Laikov grid used for
            averaging the prediction over rotations.
        :param rotational_average_num_additional_rotations: the number of additional
            rotations sampled from 0 to 2pi angle applied on top of the each
            Lebedev-Laikov rotation vector when performing rotational averaging.
            Defaults to 1, which means that by default only the Lebedev-Laikov grid
            is used for rotational averaging.
        :param rotational_average_batch_size: batch size to use for the rotational
            averaging. If `None`, all rotations will be computed at once.
        :param device: torch device to use for the calculation. If `None`, we will try
            the options in the model's `supported_device` in order.
        :param non_conservative: whether to use the non-conservative regime of forces
            and stresses prediction. Defaults to False. Available for all models,
            except:
                - PET-MAD models with version < 1.1.0
                - PET-SPICE models
        :param check_consistency: whether internal consistency checks should be
            performed. Mainly for developers, defaults to False.
        """
        super().__init__()

        # Branch 1: Loading from a local checkpoint
        if checkpoint_path is not None:
            model_name, size, version = parse_checkpoint_filename(checkpoint_path)
        # Branch 2: Loading from HuggingFace
        else:
            if model is None:
                raise ValueError(
                    "'model' parameter is required when not using checkpoint_path"
                )

            if model.lower() not in UPET_AVAILABLE_MODELS:
                raise ValueError(
                    f"Model {model} is not available. Please select one of the "
                    f"following: {UPET_AVAILABLE_MODELS}"
                )

            model_name, size = model.rsplit("-", 1)
            size, version = upet_resolve_model(
                model_name,
                requested_size=size,
                requested_version=version if version != "latest" else None,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)

            loaded_model = get_upet(
                model=model_name,
                size=size,
                version=version,
                checkpoint_path=checkpoint_path,
            )

        model_outputs = loaded_model.capabilities().outputs
        if non_conservative:
            selected_variant = None if variants is None else variants.get("energy")
            variant_postfix = f"/{selected_variant}" if selected_variant else ""
            nc_forces_key = "non_conservative_forces" + variant_postfix
            nc_stress_key = "non_conservative_stress" + variant_postfix
            if nc_forces_key not in model_outputs or nc_stress_key not in model_outputs:
                raise NotImplementedError(
                    "Non-conservative forces and stresses are not available for the "
                    f"model {model}, v{version}. Please run without "
                    "non_conservative=True, or choose another model."
                )

        if dtype is not None:
            if isinstance(dtype, str):
                assert dtype in STR_TO_DTYPE, f"Invalid dtype: {dtype}"
                dtype = STR_TO_DTYPE[dtype]
            loaded_model._capabilities.dtype = DTYPE_TO_STR[dtype]
            loaded_model = loaded_model.to(dtype=dtype, device=device)

        self._non_conservative = non_conservative
        selected_variant = None if variants is None else variants.get("energy")
        variant_postfix = f"/{selected_variant}" if selected_variant else ""
        self._variant_postfix = variant_postfix
        self._direct_ensemble_key_BASE = "mtt::aux::non_conservative_forces_ensemble"
        self._direct_uncertainty_key_BASE = (
            "mtt::aux::non_conservative_forces_uncertainty"
        )

        self.calculator = MetatomicCalculator(
            loaded_model,
            extensions_directory=None,
            check_consistency=check_consistency,
            device=device,
            variants=variants,
            non_conservative=non_conservative,
        )
        self.implemented_properties = self.calculator.implemented_properties

        if rotational_average_order is not None:
            self.calculator = SymmetrizedCalculator(
                self.calculator,
                l_max=rotational_average_order,
                batch_size=rotational_average_batch_size,
                store_rotational_std=True,
            )

    def calculate(
        self, atoms: Atoms, properties: List[str], system_changes: List[str]
    ) -> None:
        """
        Compute some ``properties`` with this calculator, and return them in the format
        expected by ASE.

        This is not intended to be called directly by users, but to be an implementation
        detail of ``atoms.get_energy()`` and related functions. See
        :py:meth:`ase.calculators.calculator.Calculator.calculate` for more information.

        If the `rotational_average_order` parameter is set during initialization, the
        prediction will be averaged over unique rotations in the Lebedev-Laikov grid of
        a chosen order.

        If the `rotational_average_batch_size` parameter is set during initialization,
        averaging will be performed in batches of the given size to avoid out of memory
        errors.
        """

        super().calculate(
            atoms=atoms,
            properties=properties,
            system_changes=system_changes,
        )

        self.calculator.calculate(atoms, properties, system_changes)
        self.results = self.calculator.results

    def _run_uq(
        self,
        atoms: Optional[Atoms] = None,
        per_atom: bool = False,
        key: str = "energy_uncertainty",
    ) -> np.ndarray:
        if not self.calculator._calculate_uncertainty:
            raise NotImplementedError(
                "Energy uncertainty and ensemble are not available for the selected "
                "model. For uncertainty estimates, please use one of the following "
                f"models: {UPET_UQ_SUPPORTED_MODELS}"
            )

        if atoms is None:
            if self.atoms is None:
                raise ValueError(
                    "No `atoms` provided and no previously calculated atoms found."
                )
            else:
                atoms = self.atoms

        outputs = self.calculator.run_model(
            atoms,
            outputs={key: ModelOutput(quantity="energy", unit="eV", per_atom=per_atom)},
        )

        return outputs[key].block().values.detach().cpu().numpy()

    def get_energy_uncertainty(
        self, atoms: Optional[Atoms] = None, per_atom: bool = False
    ) -> np.ndarray:
        """
        Get the energy uncertainty for a given :py:class:`ase.Atoms` object.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param per_atom: Whether to return the energy uncertainty per atom.
        :return: Energy uncertainty in numpy.ndarray format.
        """
        key = self.calculator._energy_uq_key
        return self._run_uq(atoms=atoms, per_atom=per_atom, key=key)

    def get_energy_ensemble(
        self, atoms: Optional[Atoms] = None, per_atom: bool = False
    ) -> np.ndarray:
        """
        Get the ensemble of energies for a given :py:class:`ase.Atoms` object.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param per_atom: Whether to return the energies per atom.
        :return: Energy uncertainty in numpy.ndarray format.
        """
        key = self.calculator._energy_uq_key.replace("_uncertainty", "_ensemble")
        return self._run_uq(atoms=atoms, per_atom=per_atom, key=key)

    def _run_forces_stress_uq(
        self,
        atoms: Optional[Atoms] = None,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Compute force and/or stress ensembles via Jacobian of the energy ensemble.

        Returns a tuple (forces_ensemble, stress_ensemble) where each is None if not
        requested. Forces ensemble has shape [n_atoms, 3, n_ensemble], stress ensemble
        has shape [3, 3, n_ensemble].
        """
        if not self.calculator._calculate_uncertainty:
            raise NotImplementedError(
                "Forces/stress uncertainty and ensemble are not available for the "
                "selected model. For uncertainty estimates, please use one of the "
                f"following models: {UPET_UQ_SUPPORTED_MODELS}"
            )

        if not compute_forces and not compute_stress:
            raise ValueError(
                "At least one of compute_forces or compute_stress must be True."
            )

        if atoms is None:
            if self.atoms is None:
                raise ValueError(
                    "No `atoms` provided and no previously calculated atoms found."
                )
            else:
                atoms = self.atoms

        calc = self.calculator
        # Unwrap SymmetrizedCalculator if present
        if isinstance(calc, SymmetrizedCalculator):
            calc = calc._calculator

        model = calc._model
        device = calc._device
        dtype = calc._dtype
        ensemble_key = calc._energy_uq_key.replace("_uncertainty", "_ensemble")

        # Prepare system data
        types, positions, cell, pbc = _ase_to_torch_data(
            atoms=atoms, dtype=dtype, device=device
        )

        # Build system and compute neighbor lists (without autograd)
        system = System(types, positions, cell, pbc)
        [system] = _compute_requested_neighbors(
            systems=[system],
            requested_options=model.requested_neighbor_lists(),
            check_consistency=False,
        )

        # Set up evaluation options
        outputs_request = {
            ensemble_key: ModelOutput(quantity="energy", unit="eV", per_atom=False)
        }
        eval_options = ModelEvaluationOptions(
            length_unit="angstrom",
            outputs=outputs_request,
            selected_atoms=None,
        )

        # Same workflow as in i-Pi
        def _compute_ensemble(*positions_and_strain):
            if compute_forces and compute_stress:
                pos, s = positions_and_strain
            elif compute_forces:
                (pos,) = positions_and_strain
                s = None
            else:
                (s,) = positions_and_strain
                pos = None

            # Apply strain to positions and cell if computing stress
            if s is not None:
                new_pos = (pos if pos is not None else positions) @ s
                new_cell = cell @ s
            else:
                new_pos = pos
                new_cell = cell

            new_system = System(types, new_pos, new_cell, pbc)
            for nl_options in system.known_neighbor_lists():
                neighbors = mts.detach_block(system.get_neighbor_list(nl_options))
                register_autograd_neighbors(new_system, neighbors)
                new_system.add_neighbor_list(nl_options, neighbors)

            result = model(
                [new_system],
                eval_options,
                check_consistency=False,
            )
            # shape: [1, n_ensemble] -> [n_ensemble]
            return result[ensemble_key].block().values.squeeze(0)

        # Build inputs tuple for jacobian
        inputs = []
        if compute_forces:
            inputs.append(positions)
        strain = torch.eye(3, device=device, dtype=dtype)
        if compute_stress:
            inputs.append(strain)

        jacobians = torch.autograd.functional.jacobian(
            _compute_ensemble,
            tuple(inputs),
            vectorize=False,
        )

        # jacobian returns a single tensor for 1 input, tuple for multiple
        if not isinstance(jacobians, tuple):
            jacobians = (jacobians,)

        forces_ensemble = None
        stress_ensemble = None
        idx = 0

        if compute_forces:
            # jacobian shape: [n_ensemble, n_atoms, 3]
            forces_ensemble = -jacobians[idx].detach().cpu().double().numpy()
            forces_ensemble = forces_ensemble.transpose(
                1, 2, 0
            )  # [n_atoms, 3, n_ensemble]
            # remove the mean over atoms for each ensemble member to impose
            # translational invariance
            forces_ensemble = forces_ensemble - np.mean(
                forces_ensemble, axis=0, keepdims=True
            )
            idx += 1

        if compute_stress:
            # jacobian shape: [n_ensemble, 3, 3]
            stress_jac = jacobians[idx].detach().cpu().double().numpy()
            volume = atoms.cell.volume
            # [3, 3, n_ensemble]
            stress_ensemble = stress_jac.transpose(1, 2, 0) / volume

        return forces_ensemble, stress_ensemble

    @property
    def _direct_ensemble_key(self) -> str:
        return self._direct_ensemble_key_BASE + self._variant_postfix

    @property
    def _direct_uncertainty_key(self) -> str:
        return self._direct_uncertainty_key_BASE + self._variant_postfix

    def _run_direct_forces_uq(self, atoms: Optional[Atoms] = None) -> np.ndarray:
        """
        Get the direct forces ensemble from the model.

        :return: Forces ensemble as numpy.ndarray with shape [n_atoms, 3, n_ensemble].
        """
        if atoms is None:
            if self.atoms is None:
                raise ValueError(
                    "No `atoms` provided and no previously calculated atoms found."
                )
            else:
                atoms = self.atoms

        calc = self.calculator
        if isinstance(calc, SymmetrizedCalculator):
            calc = calc._calculator

        model_outputs = calc._model.capabilities().outputs
        if self._direct_ensemble_key not in model_outputs:
            raise NotImplementedError(
                f"Direct forces ensemble ({self._direct_ensemble_key}) is not "
                "available for the selected model."
            )

        outputs = calc.run_model(
            atoms,
            outputs={
                self._direct_ensemble_key: ModelOutput(
                    quantity="force", unit="eV/Angstrom", per_atom=True
                )
            },
        )

        # shape: [n_atoms, 3 * n_ensemble] -> [n_atoms, 3, n_ensemble]
        values = (
            outputs[self._direct_ensemble_key].block().values.detach().cpu().numpy()
        )
        return values.reshape(len(atoms), 3, -1)

    def _run_direct_forces_uncertainty(
        self, atoms: Optional[Atoms] = None
    ) -> np.ndarray:
        """
        Get the built-in direct forces uncertainty from the model.

        :return: Forces uncertainty as numpy.ndarray with shape [n_atoms, 3].
        """
        if atoms is None:
            if self.atoms is None:
                raise ValueError(
                    "No `atoms` provided and no previously calculated atoms found."
                )
            else:
                atoms = self.atoms

        calc = self.calculator
        if isinstance(calc, SymmetrizedCalculator):
            calc = calc._calculator

        model_outputs = calc._model.capabilities().outputs
        if self._direct_uncertainty_key not in model_outputs:
            raise NotImplementedError(
                f"Direct forces uncertainty ({self._direct_uncertainty_key}) is not "
                "available for the selected model."
            )

        outputs = calc.run_model(
            atoms,
            outputs={
                self._direct_uncertainty_key: ModelOutput(
                    quantity="force", unit="eV/Angstrom", per_atom=True
                )
            },
        )

        # shape: [n_atoms, 3, 1] -> [n_atoms, 3]
        values = (
            outputs[self._direct_uncertainty_key].block().values.detach().cpu().numpy()
        )
        return values.squeeze(-1)

    def _resolve_forces_method(self, method: Optional[str]) -> str:
        """Resolve the default forces method based on the calculator mode."""
        if method is None:
            return "direct" if self._non_conservative else "conservative"
        return method

    def get_forces_ensemble(
        self, atoms: Optional[Atoms] = None, method: Optional[str] = None
    ) -> np.ndarray:
        """
        Get the ensemble of forces for a given :py:class:`ase.Atoms` object.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param method: Method to compute the forces ensemble. One of:

            - ``"conservative"`` (default when ``non_conservative=False``): forces
              derived from the energy ensemble via automatic differentiation.
            - ``"direct"`` (default when ``non_conservative=True``): forces ensemble
              predicted directly by the model. When the calculator
              is in conservative mode (``non_conservative=False``), the ensemble is
              shifted so its mean matches the conservative forces.

        :return: Forces ensemble as numpy.ndarray with shape [n_atoms, 3, n_ensemble],
            in eV/Angstrom.
        """
        method = self._resolve_forces_method(method)

        if method == "conservative":
            if self._non_conservative:
                raise ValueError(
                    "method='conservative' is not available when the calculator was "
                    "initialized with non_conservative=True."
                )
            forces_ensemble, _ = self._run_forces_stress_uq(
                atoms=atoms, compute_forces=True, compute_stress=False
            )
            return forces_ensemble

        elif method == "direct":
            direct_ensemble = self._run_direct_forces_uq(atoms=atoms)

            if not self._non_conservative:
                # Shift ensemble so its mean matches conservative forces
                if atoms is None:
                    atoms = self.atoms
                atoms.calc = self
                conservative_forces = atoms.get_forces()  # [n_atoms, 3]

                direct_mean = np.mean(direct_ensemble, axis=2)  # [n_atoms, 3]
                shift = conservative_forces - direct_mean  # [n_atoms, 3]
                direct_ensemble = direct_ensemble + shift[:, :, np.newaxis]

            return direct_ensemble

        else:
            raise ValueError(
                f"Unknown method '{method}'. Must be one of: 'conservative', 'direct'."
            )

    def get_forces_uncertainty(
        self, atoms: Optional[Atoms] = None, method: Optional[str] = None
    ) -> np.ndarray:
        """
        Get the forces uncertainty for a given :py:class:`ase.Atoms` object.

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param method: Method to compute the forces uncertainty. One of:

            - ``"conservative"``: standard deviation of the conservative forces
              ensemble (derived from energy ensemble via autograd).
            - ``"direct"``: built-in uncertainty from the model
              (``mtt::aux::non_conservative_forces_uncertainty``).

        :return: Forces uncertainty as numpy.ndarray with shape [n_atoms, 3],
            in eV/Angstrom.
        """
        method = self._resolve_forces_method(method)

        if method == "direct":
            return self._run_direct_forces_uncertainty(atoms=atoms)

        forces_ensemble = self.get_forces_ensemble(atoms=atoms, method=method)
        return np.std(forces_ensemble, axis=2)

    def get_stress_ensemble(
        self, atoms: Optional[Atoms] = None, voigt: bool = True
    ) -> np.ndarray:
        """
        Get the ensemble of stresses for a given :py:class:`ase.Atoms` object.

        Stresses are computed as the derivative of the energy ensemble with
        respect to strain (conservative stresses).

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param voigt: If ``True`` (default), return stresses in Voigt notation with
            shape [6, n_ensemble] (xx, yy, zz, yz, xz, xy). If ``False``, return
            full 3x3 tensors with shape [3, 3, n_ensemble].
        :return: Stress ensemble in eV/Angstrom^3.
        """
        _, stress_ensemble = self._run_forces_stress_uq(
            atoms=atoms, compute_forces=False, compute_stress=True
        )
        if voigt:
            assert stress_ensemble is not None  # for mypy
            # [3, 3, n_ensemble] -> [6, n_ensemble]
            n_ensemble = stress_ensemble.shape[2]
            stress_ensemble = np.array(
                [
                    _full_3x3_to_voigt_6_stress(stress_ensemble[:, :, i])
                    for i in range(n_ensemble)
                ]
            ).T
        return stress_ensemble

    def get_stress_uncertainty(
        self, atoms: Optional[Atoms] = None, voigt: bool = True
    ) -> np.ndarray:
        """
        Get the stress uncertainty for a given :py:class:`ase.Atoms` object.

        Uncertainty is computed as the standard deviation of the stress ensemble
        (conservative stresses derived from the energy ensemble).

        :param atoms: ASE atoms object. If ``None``, the last calculated atoms will be
            used.
        :param voigt: If ``True`` (default), return uncertainty in Voigt notation with
            shape [6] (xx, yy, zz, yz, xz, xy). If ``False``, return full 3x3 tensor
            with shape [3, 3].
        :return: Stress uncertainty in eV/Angstrom^3.
        """
        stress_ensemble = self.get_stress_ensemble(atoms=atoms, voigt=voigt)
        return np.std(stress_ensemble, axis=-1)


ENERGY_LOWER_BOUND = -159.6456  # Lower bound of the energy grid for DOS
ENERGY_UPPER_BOUND = 79.1528 + 1.5  # Upper bound of the energy grid for DOS
ENERGY_INTERVAL = 0.05  # Interval of the energy grid for DOS

# If we want to calculate the Fermi level at a given temperature, we need to search
# it around the Fermi level at 0 K. To do this, we first set a certain energy window
# with a certain number of grid points to calculate the integrated DOS. Next, we
# interpolate the integrated DOS to a finer grid and find the Fermi level that
# gives the correct number of electrons.
ENERGY_WINDOW = 0.5
ENERGY_GRID_NUM_POINTS_COARSE = 1000
ENERGY_GRID_NUM_POINTS_FINE = 10000


class PETMADDOSCalculator:
    """
    PET-MAD DOS Calculator
    """

    def __init__(
        self,
        version: str = "latest",
        model_path: Optional[str] = None,
        bandgap_model_path: Optional[str] = None,
        *,
        check_consistency: bool = False,
        device: Optional[str] = None,
    ):
        """
        :param version: PET-MAD-DOS version to use. Defaults to the latest stable
            version.
        :param model_path: path to a Torch-Scripted model file to load the model from.
            If provided, the `version` parameter is ignored.
        :param bandgap_model_path: path to a PyTorch checkpoint file with the bandgap
            model. If provided, the `version` parameter is ignored.
        :param check_consistency: should we check the model for consistency when
            running, defaults to False.
        :param device: torch device to use for the calculation. If `None`, we will try
            the options in the model's `supported_device` in order.

        """
        if version == "latest":
            version = Version(PET_MAD_DOS_LATEST_STABLE_VERSION)
        if not isinstance(version, Version):
            version = Version(version)

        model = get_pet_mad_dos(version=version, model_path=model_path)
        bandgap_model = _get_bandgap_model(
            version=version, model_path=bandgap_model_path
        )

        self.calculator = MetatomicCalculator(
            model,
            additional_outputs={},
            check_consistency=check_consistency,
            device=device,
        )
        self._bandgap_model = bandgap_model

        n_points = np.ceil((ENERGY_UPPER_BOUND - ENERGY_LOWER_BOUND) / ENERGY_INTERVAL)
        self._energy_grid = (
            torch.arange(n_points) * ENERGY_INTERVAL + ENERGY_LOWER_BOUND
        )

    def calculate_dos(
        self, atoms: Union[Atoms, List[Atoms]], per_atom: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the density of states for a given ase.Atoms object,
        or a list of ase.Atoms objects.

        :param atoms: ASE atoms object or a list of ASE atoms objects
        :param per_atom: Whether to return the density of states per atom.
        :return: Energy grid and corresponding DOS values in torch.Tensor format.
        """
        results = self.calculator.run_model(
            atoms, outputs={"mtt::dos": ModelOutput(per_atom=per_atom)}
        )
        dos = results["mtt::dos"].block().values
        return self._energy_grid.clone(), dos

    def calculate_bandgap(
        self, atoms: Union[Atoms, List[Atoms]], dos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Calculate the bandgap for a given ase.Atoms object,or a list of ase.Atoms
        objects. By default, the density of states is first calculated using the
        `calculate_dos` method, and the the bandgap is derived from the DOS by a
        BandgapModel. Alternatively, the density of states can be provided as an
        input parameter to avoid re-calculating the DOS.

        :param atoms: ASE atoms object or a list of ASE atoms objects
        :param dos: Density of states for the given atoms. If not provided, the
            density of states is calculated using the `calculate_dos` method.
        :return: bandgap values for each ase.Atoms object object stored in a
            torch.Tensor format.
        """
        if isinstance(atoms, Atoms):
            atoms = [atoms]
        if dos is None:
            _, dos = self.calculate_dos(atoms, per_atom=False)
        if dos.shape[0] != len(atoms):
            raise ValueError(
                f"The provided DOS is inconsistent with the provided `atoms` "
                f"parameter: {len(atoms)} != {dos.shape[0]}. Please either set "
                "`dos = None` or provide a consistent DOS, computed with "
                "`per_atom = False`."
            )
        num_atoms = torch.tensor([len(item) for item in atoms], device=dos.device)
        dos = dos / num_atoms.unsqueeze(1)
        bandgap = self._bandgap_model(
            dos.unsqueeze(1)
        ).detach()  # Need to make the inputs [n_predictions, 1, 4806]
        bandgap = torch.nn.functional.relu(bandgap).squeeze()
        return bandgap

    def calculate_efermi(
        self,
        atoms: Union[Atoms, List[Atoms]],
        dos: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """
        Get the Fermi energy for a given ase.Atoms object, or a list of ase.Atoms
        objects, based on a predicted density of states at a given temperature.
        By default, the density of states is first calculated using the `calculate_dos`
        method, and the Fermi level is calculated at T=0 K. Alternatively, the density
        of states can be provided as an input parameter to avoid re-calculating the DOS.

        :param atoms: ASE atoms object or a list of ASE atoms objects
        :param dos: Density of states for the given atoms. If not provided, the
            density of states is calculated using the `calculate_dos` method.
        :param temperature: Temperature (K). Defaults to 0 K.
        :return: Fermi energy for each ase.Atoms object stored in a torch.Tensor
        format.
        """
        if isinstance(atoms, Atoms):
            atoms = [atoms]
        if dos is None:
            _, dos = self.calculate_dos(atoms, per_atom=False)
        if dos.shape[0] != len(atoms):
            raise ValueError(
                f"The provided DOS is inconsistent with the provided `atoms` "
                f"parameter: {len(atoms)} != {dos.shape[0]}. Please either set "
                "`dos = None` or provide a consistent DOS, computed with "
                "`per_atom = False`."
            )
        cdos = torch.cumulative_trapezoid(dos, dx=ENERGY_INTERVAL)
        num_electrons = get_num_electrons(atoms)
        num_electrons.to(dos.device)
        efermi_indices = torch.argmax(
            (cdos > num_electrons.unsqueeze(1)).float(), dim=1
        )
        efermi = self._energy_grid[efermi_indices]
        if temperature > 0.0:
            efermi_grid_trial = torch.linspace(
                efermi.min() - ENERGY_WINDOW,
                efermi.max() + ENERGY_WINDOW,
                ENERGY_GRID_NUM_POINTS_COARSE,
            )
            occupancies = fermi_dirac_distribution(
                self._energy_grid.unsqueeze(0),
                efermi_grid_trial.unsqueeze(1),
                temperature,
            )
            idos = torch.trapezoid(dos.unsqueeze(1) * occupancies, self._energy_grid)
            idos_interp = torch.nn.functional.interpolate(
                idos.unsqueeze(0),
                size=ENERGY_GRID_NUM_POINTS_FINE,
                mode="linear",
                align_corners=True,
            )[0]
            efermi_grid_interp = torch.nn.functional.interpolate(
                efermi_grid_trial.unsqueeze(0).unsqueeze(0),
                size=ENERGY_GRID_NUM_POINTS_FINE,
                mode="linear",
                align_corners=True,
            )[0][0]
            # Soft approximation of argmax using temperature scaling
            residue = idos_interp - num_electrons.unsqueeze(1)
            # Use softmax with a sharp temperature to approximate argmax
            tau = 0.0001  # Small temperature for sharp approximation
            weights = torch.softmax(-torch.abs(residue) / tau, dim=1)
            efermi = torch.sum(weights * efermi_grid_interp.unsqueeze(0), dim=1)
        return efermi
