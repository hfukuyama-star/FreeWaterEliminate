"""MP-ASL_DANTE: multiparametric ASL CBF/CBVa/ATT/TTT estimation.

Python implementation of the MRI-based cerebral blood flow measurement
method of Ishida et al., "Comparison between multiparametric arterial spin
labeling and [15O]H2O positron emission tomography in patients with
moyamoya disease", Magn Reson Med 2026;95:506-516 (doi:10.1002/mrm.70045).

Modules
-------
model
    Two-compartment kinetic model (Eqs. 1-7) and sequence timing.
simulation
    Training-data generation with Rician noise (Section 2.3).
networks / training
    Parameter-estimating DNNs and their training loop (require PyTorch).
fitting
    Voxelwise nonlinear least-squares alternative (NumPy/SciPy only).
estimation
    Map estimation from measured images, NIfTI I/O.
"""

from .model import (
    DEFAULT_CONSTANTS,
    DEFAULT_SEQUENCE,
    ModelConstants,
    SequenceParams,
    cbva_from_transit_times,
    delta_m_mv,
    delta_m_tissue,
    delta_m_total,
    simulate_signals,
    ttt_from_cbva,
)
from .simulation import (
    ParameterRanges,
    TrainingSet,
    add_rician_noise,
    generate_dataset,
    sample_parameters,
)
from .fitting import FitResult, fit_signals, fit_voxel
from .estimation import estimate_maps, load_signals_nifti, save_maps_nifti

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CONSTANTS",
    "DEFAULT_SEQUENCE",
    "ModelConstants",
    "SequenceParams",
    "ParameterRanges",
    "TrainingSet",
    "FitResult",
    "cbva_from_transit_times",
    "delta_m_mv",
    "delta_m_tissue",
    "delta_m_total",
    "simulate_signals",
    "ttt_from_cbva",
    "add_rician_noise",
    "generate_dataset",
    "sample_parameters",
    "fit_signals",
    "fit_voxel",
    "estimate_maps",
    "load_signals_nifti",
    "save_maps_nifti",
]
