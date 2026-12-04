"""Experimental tools: the idea is implemented and tested for correctness, but the benefit is not established.

Nothing here is used by the rest of kanscope, and names or behaviour may change without notice. Use
``from kanscope import experimental as kx``. Measured status of each tool (studies of 2026-12, synthetic data; see
CHANGELOG.md and docs/manual/12_experimental.md):

| tool | what it does | status |
|---|---|---|
| shape_tests, edge_test | "absent / straight line / curved" for each edge | too many false edges on pure noise (13.7 % against 5 % nominal) |
| pursuit, stuck_check | warns when a one-direction model beats the trained network | no false alarm in 88; sees 5 to 8 of 32 stuck trainings |
| set_directions, pursuit_directions, fit_curriculum, fit_started, clipped_predictor | other starting points for training | a pre-specified confirmation (168 datasets) supported none of its five hypotheses |
| fit_anchored, AnchoredKAN | linear model plus a KAN on its residual | construction tested; benefit on real data not tested |
| losses | quantile and Gaussian-CRPS losses for ``fit(loss=)`` | work as designed; outside the main scope of the library |

The function-level penalties ``fit(slope=, curvature=)`` are also experimental (benefit not tested); they stay
arguments of ``fit`` with default 0.
"""

from . import losses
from .anchor import AnchoredKAN, fit_anchored
from .curvature import EdgeTest, edge_test, shape_tests
from .starts import (Pursuit, StartReport, StuckReport, clipped_predictor, fit_curriculum, fit_started, pursuit,
                     pursuit_directions, set_directions, stuck_check)

__all__ = ["losses", "AnchoredKAN", "fit_anchored", "EdgeTest", "edge_test", "shape_tests", "Pursuit", "StartReport",
           "StuckReport", "clipped_predictor", "fit_curriculum", "fit_started", "pursuit", "pursuit_directions",
           "set_directions", "stuck_check"]
