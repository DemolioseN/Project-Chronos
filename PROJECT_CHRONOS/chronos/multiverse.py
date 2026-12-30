"""Evidence-aware catalog of speculative multiverse-related hypotheses.

The catalog separates a framework's motivation from evidence for other
universes, observable tests, and claims about travel. It is not a simulator
for inter-universe travel.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Source:
    citation: str
    url: str
    relevance: str


@dataclass(frozen=True)
class Hypothesis:
    name: str
    framework: str
    status: str
    claim: str
    evidence_summary: str
    observable_predictions: tuple[str, ...]
    test_methods: tuple[str, ...]
    falsification_criteria: tuple[str, ...]
    testability: str
    travel_assessment: str
    assumptions: tuple[str, ...] = field(default_factory=tuple)
    parameters: dict[str, Any] = field(default_factory=dict)
    limitation: str = ""
    sources: tuple[Source, ...] = field(default_factory=tuple)


CATALOG = (
    Hypothesis(
        name="Many-worlds interpretation",
        framework="Quantum foundations",
        status="Interpretation of quantum mechanics; no evidence of travel between branches",
        claim=(
            "The universal quantum state evolves unitarily; branching is an "
            "interpretive account of outcomes, not a demonstrated set of "
            "reachable locations."
        ),
        evidence_summary=(
            "Quantum experiments support quantum-mechanical predictions, but "
            "those predictions are shared with other interpretations. They do "
            "not establish that other branches are independently observable."
        ),
        observable_predictions=(
            "No experimentally confirmed prediction unique to the many-worlds "
            "interpretation is currently established.",
            "A proposed modification to ordinary unitary quantum predictions "
            "would be a separate, testable model and must specify its own signal.",
        ),
        test_methods=(
            "Test quantum theory's quantitative predictions in controlled "
            "interference and measurement experiments.",
            "For any proposed variant, state a quantitative outcome that differs "
            "from standard unitary quantum mechanics and compare it with data.",
        ),
        falsification_criteria=(
            "There is no known experiment that uniquely falsifies many-worlds "
            "while leaving empirically equivalent unitary interpretations intact.",
            "A confirmed failure of a shared quantum prediction would challenge "
            "the shared theory, not single out many-worlds by itself.",
        ),
        testability="Interpretation currently lacks a distinctive empirical test.",
        travel_assessment=(
            "The interpretation supplies no known interaction, control method, "
            "or physical route for visiting or communicating with another branch."
        ),
        assumptions=("Universal quantum state", "Unitary evolution"),
        limitation=(
            "Do not treat the word 'worlds' as evidence for accessible places "
            "or a travel mechanism."
        ),
        sources=(
            Source(
                citation=(
                    "H. Everett III, 'Relative State Formulation of Quantum "
                    "Mechanics' (1957)"
                ),
                url="https://doi.org/10.1103/RevModPhys.29.454",
                relevance=(
                    "Foundational presentation of the relative-state "
                    "formulation; not evidence of inter-branch travel."
                ),
            ),
        ),
    ),
    Hypothesis(
        name="Eternal inflation and bubble universes",
        framework="Inflationary cosmology",
        status="Speculative cosmological scenario; no confirmed bubble-collision signal",
        claim=(
            "Some inflationary models allow inflation to continue in parts of "
            "spacetime while separate bubble regions form."
        ),
        evidence_summary=(
            "Inflation is a broad family of early-universe models, not a direct "
            "observation of other bubbles. Searches for proposed collision "
            "signatures have not established evidence for bubble universes."
        ),
        observable_predictions=(
            "In specific bubble-nucleation models, a collision could leave a "
            "model-dependent disk-like temperature or polarization pattern in "
            "the cosmic microwave background.",
            "The predicted signal depends on model parameters and may be absent "
            "or too weak to observe."
        ),
        test_methods=(
            "Compare explicit collision templates against cosmic microwave "
            "background temperature and polarization maps.",
            "Report foreground treatment, search statistic, sensitivity, and "
            "the parameter ranges actually tested."
        ),
        falsification_criteria=(
            "If a specified model predicts a signal above a defined detection "
            "threshold and repeated analyses find none, that model or parameter "
            "region is disfavored or excluded.",
            "A null search does not by itself falsify all inflationary models "
            "or every version of eternal inflation."
        ),
        testability=(
            "Some versions have indirect, model-dependent observational tests; "
            "a detected pattern would require independent validation and "
            "exclusion of ordinary foregrounds and systematics."
        ),
        travel_assessment=(
            "Even if other bubbles exist, their separation and causal structure "
            "provide no known route for a spacecraft to reach them."
        ),
        assumptions=(
            "An inflationary model with suitable dynamics",
            "A mechanism permitting continued inflation and bubble nucleation",
        ),
        limitation=(
            "A candidate sky pattern would test a specific cosmological model; "
            "it would not demonstrate access to another bubble."
        ),
        sources=(
            Source(
                citation=(
                    "S. M. Feeney et al., 'First Observational Tests of Eternal "
                    "Inflation: Analysis Methods and WMAP 7-Year Results' (2011)"
                ),
                url="https://doi.org/10.1103/PhysRevLett.107.071301",
                relevance=(
                    "Develops and applies a search for bubble-collision "
                    "signatures; the search did not establish a detection."
                ),
            ),
        ),
    ),
    Hypothesis(
        name="Brane-world and extra-dimension models",
        framework="Higher-dimensional gravity and particle physics",
        status="Speculative theoretical frameworks; no confirmed extra dimension",
        claim=(
            "Some theories propose additional spatial dimensions and describe "
            "our observable universe as confined to a lower-dimensional brane."
        ),
        evidence_summary=(
            "No extra dimension or other brane has been confirmed. Experiments "
            "constrain specific models through gravity measurements and "
            "high-energy searches."
        ),
        observable_predictions=(
            "Some models predict deviations from Newton's inverse-square law "
            "at short distances.",
            "Some models predict Kaluza-Klein states or missing-energy signatures "
            "in particle collisions."
        ),
        test_methods=(
            "Measure gravitational forces at short distances and compare with "
            "the inverse-square law.",
            "Search collider data for model-specific resonances or missing-energy "
            "signals, accounting for backgrounds and detector limits."
        ),
        falsification_criteria=(
            "A model is constrained or ruled out where it predicts a signal "
            "larger than experimental sensitivity and that signal is absent.",
            "A null result limits model parameters; it does not rule out every "
            "possible extra-dimension theory."
        ),
        testability=(
            "Many specific models have indirect tests, but predictions vary "
            "widely and no test implies that another brane is reachable."
        ),
        travel_assessment=(
            "No experimentally validated mechanism is known to leave our brane, "
            "reach another, or transport a vehicle between them."
        ),
        assumptions=(
            "Additional spatial dimensions",
            "A specified mechanism localizing ordinary matter",
        ),
        limitation=(
            "Mathematical existence of extra-dimensional solutions is not "
            "evidence that other branes exist or can be visited."
        ),
        sources=(
            Source(
                citation=(
                    "E. G. Adelberger, J. H. Gundlach, B. R. Heckel, S. Hoedl, "
                    "and S. Schlamminger, 'Torsion Balance Experiments: A "
                    "Low-Energy Frontier of Particle Physics' (2009)"
                ),
                url="https://doi.org/10.1016/j.ppnp.2008.08.002",
                relevance=(
                    "Reviews precision tests of gravity, including constraints "
                    "relevant to short-distance deviations."
                ),
            ),
        ),
    ),
)


def list_hypotheses() -> tuple[Hypothesis, ...]:
    """Return the immutable catalog of hypotheses and their testability records."""
    return CATALOG
