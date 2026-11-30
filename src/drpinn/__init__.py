"""drpinn — research prototype: physics-informed retinal hemodynamic risk mapping for DR.

RESEARCH PROTOTYPE ONLY. Not a medical device. Model-derived hemodynamic
estimates are experimental, rest on stated assumptions, and require
independent clinical validation before any clinical use.
"""

__version__ = "0.10.1"  # 0.10.1 web front end (Aditi) wired to the trained models; Milestones 1-14; 0.8.1 provenance checks, 0.8.2 saved dashboard (step 16c),
#                         0.9.0 M12 evaluation, M13 PSO offsets, M14 physics fusion + HRF-AV,
#                         0.10.0 M15 stronger triage CNN

DISCLAIMER = (
    "Research prototype, not a medical device. Model-derived risk estimates are "
    "experimental, depend on stated modelling assumptions, and require independent "
    "clinical validation."
)
