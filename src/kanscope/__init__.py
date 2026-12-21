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
from . import losses, resample
from .anchor import AnchoredKAN, fit_anchored
from .basins import Basin, BasinReport, basins
from .sobol import DependentSobol, SobolReport, closed_index, sobol, sobol_dependent, sobol_mc
from . import benchmarks
from .units import DimensionalKAN, PiBasis, dimension, fit_dimensional, homogeneity_residual, pi_groups
from .laplace import LaplacePosterior, laplace_posterior
from .symbolic import FORMS, EdgeForms, edge_forms, register_form, symbolic_posterior

from .curvature import EdgeTest, edge_test, shape_tests
from .starts import (Pursuit, StartReport, StuckReport, clipped_predictor, fit_curriculum, fit_started, pursuit, pursuit_directions, set_directions,
                     stuck_check)
from .uniqueness import (DistillReport, HypothesisReport, UniquenessRegime, WidthReport, check_hypotheses, detect_width, distill,
                         mixed_hessian, uniqueness_regime)
from .prune import PrunePath, PruneStep, active_structure, compact, edge_costs, prune, prune_to_unique
