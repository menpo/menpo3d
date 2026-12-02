from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray


def check_max_iters(max_iters: int | list[int], n_scales: int) -> NDArray[np.int64]:
    r"""
    Function that checks the value of a `max_iters` parameter defined for
    multiple scales. It must be `int` or `list` of `int`.

    Parameters
    ----------
    max_iters : `int` or `list` of `int`
        The value to check.
    n_scales : `int`
        The number of scales.

    Returns
    -------
    max_iters : `list` of `int`
        The list of values per scale.

    Raises
    ------
    ValueError
        max_iters can be integer, integer list containing 1 or {n_scales}
        elements or None
    """
    if isinstance(max_iters, int):
        per_scale = [np.round(max_iters / n_scales) for _ in range(n_scales)]
    elif len(max_iters) == 1 and n_scales > 1:
        per_scale = [np.round(max_iters[0] / n_scales) for _ in range(n_scales)]
    elif len(max_iters) != n_scales:
        raise ValueError(
            "max_iters can be integer, integer list "
            "containing 1 or {} elements or "
            "None".format(n_scales)
        )
    else:
        per_scale = list(max_iters)
    return np.require(per_scale, dtype=np.int64)


def check_multi_scale_param(
    n_scales: int, types: tuple[Any, ...], param_name: str, param: Any
) -> list[Any]:
    r"""
    General function for checking a parameter defined for multiple scales. It
    raises an error if the parameter is not an iterable with the correct size and
    correct types.

    Parameters
    ----------
    n_scales : `int`
        The number of scales.
    types : `tuple`
        The `tuple` of variable types that the parameter is allowed to have.
        It can also contain ``None``.
    param_name : `str`
        The name of the parameter.
    param : `types` or `list` of `types`
        The parameter value.

    Returns
    -------
    param : `list` of `types`
        The list of values per scale.

    Raises
    ------
    ValueError
        {param_name} must be in {types} or a list/tuple of {types} with the same
        length as the number of scales
    """
    error_msg = (
        "{0} must be in {1} or a list/tuple of "
        "{1} with the same length as the number "
        "of scales".format(param_name, types)
    )

    none_in_types = False
    kept_types: list[Any] = []
    for i in types:
        if i is None:
            none_in_types = True
        else:
            kept_types.append(i)
    new_types = tuple(kept_types)

    # Could be a single value - or we have an error
    if none_in_types:
        if isinstance(param, new_types) or param is None:
            return [param] * n_scales
        elif not isinstance(param, Iterable):
            raise ValueError(error_msg)
    else:
        if isinstance(param, new_types):
            return [param] * n_scales
        elif not isinstance(param, Iterable):
            raise ValueError(error_msg)

    # Must be an iterable object
    param = list(param)
    len_param = len(param)
    if none_in_types:
        isinstance_all_in_param = all(
            isinstance(p, new_types) or p is None for p in param
        )
    else:
        isinstance_all_in_param = all(isinstance(p, new_types) for p in param)

    if len_param == 1 and isinstance_all_in_param:
        return list(param) * n_scales
    elif len_param == n_scales and isinstance_all_in_param:
        return list(param)
    else:
        raise ValueError(error_msg)


def check_parameters(
    parameters: NDArray[Any] | list[float] | None, n_active_components: int
) -> NDArray[Any]:
    if parameters is None:
        return np.zeros(n_active_components)
    elif len(parameters) > n_active_components:
        return np.asarray(parameters[:n_active_components])
    elif len(parameters) < n_active_components:
        padded = np.zeros(n_active_components)
        padded[: len(parameters)] = np.asarray(parameters)
        return padded
    return np.asarray(parameters)
