"""Historical imports for canonical penalized Cox validation and introspection.

Validation now belongs to ``_penalized_cox_cv`` and the public class owns its
actual docstring. Importing or reloading this compatibility module never mutates
either owner.
"""

from __future__ import annotations

from . import _penalized_cox_cv as _cv_module

_validate_alpha_grid_strict = _cv_module._validate_alpha_grid
_ORIGINAL_VALIDATE_ALPHA_GRID = _cv_module._validate_alpha_grid_unchecked


__all__ = ["_validate_alpha_grid_strict"]
