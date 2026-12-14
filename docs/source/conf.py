"""Sphinx configuration for BioMonteCarlo."""

from pathlib import Path
from martinpdes_docs import configure

root = Path(__file__).resolve().parents[2]
globals().update(configure(
    project="BioMonteCarlo", package="BioMonteCarlo", repository="MartinPdeS/BioMonteCarlo",
    version=(root / "BioMonteCarlo" / "VERSION").read_text().strip(),
    gallery_options={"ignore_pattern": r"^__"},
    logo="../images/logo-light.svg", logo_text="",
    html_theme_options={"logo": {"image_dark": "../images/logo-dark.svg"}, "check_switcher": False},
))
html_favicon = None
