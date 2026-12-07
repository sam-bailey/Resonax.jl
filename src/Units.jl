# Canonical unit scales at physical boundaries.
# Internal energies and mass-energies use MeV, lengths use fm, and
# reduced-width amplitudes use MeV^(1/2).

"""Reduced Planck constant times speed of light in MeV fm (CODATA)."""
const HBAR_C_MEV_FM = 197.3269804593025

"""Fine-structure constant alpha (CODATA)."""
const FINE_STRUCTURE_CONSTANT = 0.0072973525643

"""Conversion factor from keV to MeV."""
const KEV_TO_MEV = 1.0e-3

"""Conversion factor from keV^(1/2) to MeV^(1/2)."""
const SQRT_KEV_TO_SQRT_MEV = sqrt(KEV_TO_MEV)

"""Conversion factor from fm^2 to barn."""
const FM2_TO_BARN = 0.01

"""Conversion factor from barn to fm^2."""
const BARN_TO_FM2 = 100.0

"""Conversion factor from fm^2 to millibarn."""
const FM2_TO_MILLIBARN = 10.0

"""Conversion factor from millibarn to fm^2."""
const MILLIBARN_TO_FM2 = 0.1
