"""
Infrastructure layer: training orchestration and artifact caching.

Distinct from `services/`: this package has no domain business rules
(no severity/recommendation decisions), only "get me trained artifacts,
training if needed." See docs/adr/0001-domain-layer.md.
"""

from __future__ import annotations
