# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``material_library``: media whose optical constants were published as a formula.

``material_library["Ag"].medium`` is the first variant of silver and
``material_library["Ag"]["RakicLorentzDrude1998"]`` the one with that name; ``.variants`` lists them.
Keys and variant names are those of Tidy3D's library, which has many more entries: fits to measured
tables, which are not repeated here. Every medium knows the band of its measurements
(``frequency_range``) and warns when a source goes beyond it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from openem.em.constants import C_0
from openem.em.dispersive import Drude, Lorentz, PoleResidue, Sellmeier
from openem.em.graphene import Graphene
from openem.em.medium import AnisotropicMedium

__all__ = ["MaterialItem", "VariantItem", "material_library"]

#: Hz per eV
_EV = 1.602176634e-19 / 6.62607015e-34


@dataclass(frozen=True)
class VariantItem:
    """One published set of optical constants. ``medium`` is a function of ``optical_axis`` (0, 1 or
    2) for a uniaxial crystal."""

    medium: object
    reference: str


@dataclass(frozen=True)
class MaterialItem:
    """A material with its published ``variants``; ``default`` names the first of them."""

    name: str
    variants: dict = field(default_factory=dict)

    @property
    def default(self) -> str:
        return next(iter(self.variants))

    @property
    def medium(self):
        return self[self.default]

    def __getitem__(self, variant: str):
        if variant not in self.variants:
            raise KeyError(f"{self.name} has no variant {variant!r}, only {', '.join(self.variants)}")
        return self.variants[variant].medium


def _band(shortest: float, longest: float) -> tuple:
    """Two wavelengths (um) as a range of frequencies."""
    return C_0 / longest, C_0 / shortest


def _glass(band: tuple, *terms) -> Sellmeier:
    """``n^2 = 1 + sum B L^2 / (L^2 - C)`` over ``terms`` ``(B, C)``."""
    return Sellmeier(coeffs=terms, frequency_range=_band(*band))


def _crystal(band: tuple, eps_inf: float, *terms) -> Lorentz:
    """The same formula with a constant ``eps_inf`` in the place of 1."""
    return Lorentz(eps_inf=eps_inf, coeffs=[(b, C_0 / np.sqrt(c), 0.0) for b, c in terms],
                   frequency_range=_band(*band))


def _lorentz_drude(photons: tuple, plasma: float, free: tuple, *bound) -> PoleResidue:
    """Free and bound electrons, all numbers but the strengths in eV: ``photons`` is the measured
    band, ``free`` the strength and damping of the intraband term, ``bound`` the strengths,
    dampings and resonances of the others."""
    strength, damping = free
    drude = Drude(coeffs=[(np.sqrt(strength) * plasma * _EV, damping * _EV)])
    lorentz = Lorentz(coeffs=[(f * (plasma / w) ** 2, w * _EV, g * _EV / 2) for f, g, w in bound])
    return PoleResidue(poles=drude.pole_residue.poles + lorentz.pole_residue.poles,
                       frequency_range=tuple(p * _EV for p in photons))


_RAKIC = ("A. D. Rakic et al., Optical properties of metallic films for vertical-cavity "
          "optoelectronic devices, Appl. Opt. 37, 5271 (1998)")
_SULTANOVA = ("N. Sultanova et al., Dispersion properties of optical polymers, Acta Physica Polonica "
              "A 116, 585 (2009)")

#: Table 1 of Rakic et al.: band, plasma energy, (f0, G0), then (f, G, w) of every bound term
_METALS = {
    "Ag": ("Silver", (0.1, 5.0), 9.01, (0.845, 0.048), (0.065, 3.886, 0.816), (0.124, 0.452, 4.481),
           (0.011, 0.065, 8.185), (0.840, 0.916, 9.083), (5.646, 2.419, 20.29)),
    "Al": ("Aluminum", (0.005, 20.0), 14.98, (0.523, 0.047), (0.227, 0.333, 0.162),
           (0.050, 0.312, 1.544), (0.166, 1.351, 1.808), (0.030, 3.382, 3.473)),
    "Au": ("Gold", (0.2, 5.0), 9.03, (0.760, 0.053), (0.024, 0.241, 0.415), (0.010, 0.345, 0.830),
           (0.071, 0.870, 2.969), (0.601, 2.494, 4.304), (4.384, 2.214, 13.32)),
    "Be": ("Beryllium", (0.02, 5.0), 18.51, (0.084, 0.035), (0.031, 1.664, 0.100),
           (0.140, 3.395, 1.032), (0.530, 4.454, 3.183), (0.130, 1.802, 4.604)),
    "Cr": ("Chromium", (0.02, 5.0), 10.75, (0.168, 0.047), (0.151, 3.175, 0.121),
           (0.150, 1.305, 0.543), (1.149, 2.676, 1.970), (0.825, 1.335, 8.775)),
    "Cu": ("Copper", (0.1, 6.0), 10.83, (0.575, 0.030), (0.061, 0.378, 0.291), (0.104, 1.056, 2.957),
           (0.723, 3.213, 5.300), (0.638, 4.305, 11.18)),
    "Ni": ("Nickel", (0.2, 5.0), 15.92, (0.096, 0.048), (0.100, 4.511, 0.174), (0.135, 1.334, 0.582),
           (0.106, 2.178, 1.597), (0.729, 6.292, 6.089)),
    "Pd": ("Palladium", (0.1, 5.0), 9.72, (0.330, 0.008), (0.649, 2.950, 0.336),
           (0.121, 0.555, 0.501), (0.638, 4.621, 1.659), (0.453, 3.236, 5.715)),
    "Pt": ("Platinum", (0.1, 5.0), 9.59, (0.333, 0.080), (0.191, 0.517, 0.780), (0.659, 1.838, 1.314),
           (0.547, 3.668, 3.141), (3.576, 8.517, 9.249)),
    "Ti": ("Titanium", (0.04, 5.0), 7.29, (0.148, 0.082), (0.899, 2.276, 0.777),
           (0.393, 2.518, 1.545), (0.187, 1.663, 2.509), (0.001, 1.762, 19.43)),
    "W": ("Tungsten", (0.1, 5.0), 13.22, (0.206, 0.064), (0.054, 0.530, 1.004), (0.166, 1.281, 1.917),
          (0.706, 3.332, 3.580), (2.590, 5.836, 7.498)),
}


def _lithium_niobate(optical_axis: int) -> AnisotropicMedium:
    """Congruent lithium niobate with its optical axis along x (0), y (1) or z (2)."""
    if optical_axis not in (0, 1, 2):
        raise ValueError(f"optical_axis must be 0, 1 or 2, not {optical_axis!r}")
    band = (0.4, 5.0)
    axes = [_glass(band, (2.6734, 0.01764), (1.2290, 0.05914), (12.614, 474.60))] * 3
    axes[optical_axis] = _glass(band, (2.9804, 0.02047), (0.5981, 0.0666), (8.9543, 416.08))
    return AnisotropicMedium(**dict(zip(("xx", "yy", "zz"), axes)))


def _library() -> dict[str, MaterialItem | Callable]:
    def item(name, **variants):
        return MaterialItem(name, {k: VariantItem(*v) for k, v in variants.items()})

    metals = {key: item(name, RakicLorentzDrude1998=(_lorentz_drude(*numbers), _RAKIC))
              for key, (name, *numbers) in _METALS.items()}
    return {**metals, **{
        "AlAs": item("Aluminum Arsenide", FernOnton1971=(
            _crystal((0.56, 2.2), 2.0792, (6.0840, 0.2822 ** 2), (1.900, 27.62 ** 2)),
            "R. E. Fern and A. Onton, Refractive index of AlAs, J. Appl. Phys. 42, 3499 (1971)")),
        "BK7": item("N-BK7 Borosilicate Glass", Zemax=(
            _glass((0.3, 2.5), (1.03961212, 0.00600069867), (0.231792344, 0.0200179144),
                   (1.01046945, 103.560653)), "SCHOTT Zemax catalog")),
        "Cellulose": item("Cellulose", Sultanova2009=(
            _glass((0.4368, 1.052), (1.124, 0.011087)), _SULTANOVA)),
        "FusedSilica": item("Fused Silica", ZemaxSellmeier=(
            _glass((0.21, 6.7), (0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2),
                   (0.8974794, 9.896161 ** 2)),
            "I. H. Malitson, Interspecimen comparison of the refractive index of fused silica, "
            "J. Opt. Soc. Am. 55, 1205 (1965)")),
        "GaAs": item("Gallium Arsenide", Skauli2003=(
            _crystal((0.97, 17.0), 5.372514, (5.466742, 0.4431307 ** 2),
                     (0.02429960, 0.8746453 ** 2), (1.957522, 36.9166 ** 2)),
            "T. Skauli et al., Improved dispersion relations for GaAs and applications to nonlinear "
            "optics, J. Appl. Phys. 94, 6447 (2003)")),
        "Ge": item("Germanium", Icenogle1976=(
            _crystal((2.5, 12.0), 9.28156, (6.72880, 0.44105), (0.21307, 3870.1)),
            "H. W. Icenogle et al., Refractive indexes and temperature coefficients of germanium and "
            "silicon, Appl. Opt. 15, 2348 (1976)")),
        "InP": item("Indium Phosphide", Pettit1965=(
            _crystal((0.95, 10.0), 7.255, (2.316, 0.6263 ** 2), (2.765, 32.935 ** 2)),
            "G. D. Pettit and W. J. Turner, Refractive index of InP, J. Appl. Phys. 36, 2081 "
            "(1965)")),
        "LiNbO3": item("Lithium Niobate", Zelmon1997=(
            _lithium_niobate,
            "D. E. Zelmon et al., Infrared corrected Sellmeier coefficients for congruently grown "
            "lithium niobate, J. Opt. Soc. Am. B 14, 3319 (1997)")),
        "PMMA": item("Poly(methyl methacrylate)", Sultanova2009=(
            _glass((0.4368, 1.052), (1.1819, 0.011313)), _SULTANOVA)),
        "Polycarbonate": item("Polycarbonate", Sultanova2009=(
            _glass((0.4368, 1.052), (1.4182, 0.021304)), _SULTANOVA)),
        "Polystyrene": item("Polystyrene", Sultanova2009=(
            _glass((0.4368, 1.052), (1.4435, 0.020216)), _SULTANOVA)),
        "Si3N4": item("Silicon Nitride", Luke2015Sellmeier=(
            _glass((0.31, 5.504), (3.0249, 0.1353406 ** 2), (40314.0, 1239.842 ** 2)),
            "K. Luke et al., Broadband mid-infrared frequency comb generation in a Si3N4 "
            "microresonator, Opt. Lett. 40, 4823 (2015)"), Philipp1973Sellmeier=(
            _glass((0.207, 1.24), (2.8939, 0.13967 ** 2)),
            "H. R. Philipp, Optical properties of silicon nitride, J. Electrochem. Soc. 120, 295 "
            "(1973)")),
        "Y2O3": item("Yttrium Oxide", Nigara1968=(
            _glass((0.25, 9.6), (2.578, 0.1387 ** 2), (3.935, 22.936 ** 2)),
            "Y. Nigara, Measurement of the optical constants of yttrium oxide, Jpn. J. Appl. Phys. 7, "
            "404 (1968)")),
        "YAG": item("Yttrium Aluminium Garnet", Zelmon1998=(
            _glass((0.4, 5.0), (2.28200, 0.01185), (3.27644, 282.734)),
            "D. E. Zelmon et al., Refractive-index measurements of undoped yttrium aluminum garnet "
            "from 0.4 to 5.0 um, Appl. Opt. 37, 4933 (1998)")),
        "cSi": item("Silicon (Crystalline)", SalzbergVilla1957=(
            _glass((1.36, 11.0), (10.6684293, 0.301516485 ** 2), (0.0030434748, 1.13475115 ** 2),
                   (1.54133408, 1104.0 ** 2)),
            "C. D. Salzberg and J. J. Villa, Infrared refractive indexes of silicon, germanium and "
            "modified selenium glass, J. Opt. Soc. Am. 47, 244 (1957)")),
        "graphene": Graphene,
    }}


material_library = _library()
