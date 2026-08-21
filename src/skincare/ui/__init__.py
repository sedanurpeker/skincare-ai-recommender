"""
UI layer: Streamlit-specific rendering built on top of domain/services.

The only package in skincare/ allowed to import streamlit. See
docs/adr/0003-streamlit-independence.md for the boundary this sits on top of.
"""

from __future__ import annotations
