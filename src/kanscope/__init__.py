"""kanscope: gauge-invariant interpretability of Kolmogorov-Arnold networks."""

__version__ = "0.2.0b1"

from .basis import BSpline, Chebyshev, Legendre, make_basis
from .layers import KANLayer
from .model import KAN, curvature_matrix, fit
from .gauge import CanonicalReport, affine_node, canonicalize, permute_nodes, random_gauge, shift_constants
from .explain import StabilityReport, input_importance, stability, variance_shares
from .identifiability import IdentifiabilityReport, gauge_basis, gauge_dimension, local_identifiability, local_rank
from .convergence import ConvergenceReport, PolishReport, convergence, polish
from .certificate import ArchitectureCertificate, architecture_certificate
from .interop import ImportReport, from_pykan
from .regularise import FunctionPenalty, hidden_clamped_fraction
from .alignment import ExplanationReport, RefitStudy, consensus_align, explanation_report, input_scores, refit_study
from . import resample
from .basins import Basin, BasinReport, basins
from .sobol import DependentSobol, SobolReport, closed_index, sobol, sobol_dependent, sobol_mc
from . import benchmarks
from .units import DimensionalKAN, PiBasis, dimension, fit_dimensional, homogeneity_residual, pi_groups
from .laplace import LaplacePosterior, laplace_posterior
from .symbolic import FORMS, EdgeForms, edge_forms, register_form, symbolic_posterior

from . import experimental

_MOVED = set(experimental.__all__)


def __getattr__(name):
    if name in _MOVED:
        raise AttributeError(f"kanscope.{name} is experimental: use kanscope.experimental.{name} "
                             "(see kanscope.experimental for the measured status of each tool)")
    raise AttributeError(f"module 'kanscope' has no attribute {name!r}")
