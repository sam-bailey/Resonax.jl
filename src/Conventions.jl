# Fixed R-matrix conventions that do not depend on AZURE2 options.

"""Amplitude convention identifier."""
const AMPLITUDE_FORM = "lane-thomas-coherent"

"""Clebsch-Gordan phase convention identifier."""
const CG_PHASE_CONVENTION = "condon-shortley"

"""Primary reference for angular-momentum algebra."""
const PRIMARY_ANGULAR_REFERENCE = "Lane and Thomas (1958)"

"""Cross-check reference for Legendre expansions."""
const LEGENDRE_CROSSCHECK_REFERENCE = "Blatt and Biedenharn (1952)"

"""Coupling order for channel spins and total angular momentum."""
const CHANNEL_SPIN_COUPLING_ORDER = (
    "projectile-spin + target-spin -> channel-spin",
    "channel-spin + orbital-angular-momentum -> total-J",
)
