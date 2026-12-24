"""SKULD v3 — approche A2 : modèles neuronaux « panel » multi-actifs (implémentation NumPy).

Note d'environnement : ``torch`` n'est pas installé dans le venv projet
(``D:/SKULD/.venv``) et ``pip`` est interdit par les règles du chantier.  Les réseaux sont donc
implémentés en NumPy pur (float32, backprop manuelle, Adam, seeds déterministes) — même
architecture et même math qu'un équivalent PyTorch.
"""
from __future__ import annotations

from skuld.models_v3.panel_mlp import PanelMLP, build_dates_blocks  # noqa: F401

__all__ = ["PanelMLP", "build_dates_blocks"]
