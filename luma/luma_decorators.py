"""
luma_decorators.py

Reusable decorators for the LUMA project.
These decorators are designed to be lightweight and safe to apply gradually
across data, model, stats and pipeline helper functions.
"""

from __future__ import annotations
from functools import wraps

DEBUG_DECORATORS = False


def set_decorator_debug(enabled=True):
    """
    Enable or disable decorator debug messages.

    Parameters
    ----------
    enabled : bool, optional
        If True, decorator messages are printed.

    Returns
    -------
    None
        The function updates the global debug flag in place.
    """
    global DEBUG_DECORATORS
    DEBUG_DECORATORS = enabled


def helper(message):
    """
    Print a debug message only when decorator debugging is enabled.

    Parameters
    ----------
    message : str
        Message to print.

    Returns
    -------
    None
        The function prints conditionally and does not return anything.
    """
    if DEBUG_DECORATORS:
        print(message)


def default(func):
    """
    Return the original function unchanged.

    Parameters
    ----------
    func : callable
        Function to decorate.

    Returns
    -------
    callable
        The same function, wrapped only for API consistency.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


def trace(_func=None, *, label=None):
    """
    Print a lightweight trace message before calling the function.

    Parameters
    ----------
    _func : callable, optional
        Function passed automatically when the decorator is used without
        arguments.
    label : str, optional
        Custom label to use in the trace message.

    Returns
    -------
    callable
        Wrapped function with optional trace output.
    """
    def decorator(func):
        name = label or func.__name__

        @wraps(func)
        def wrapper(*args, **kwargs):
            helper(f"[TRACE] {name}")
            return func(*args, **kwargs)

        return wrapper

    if _func is None:
        return decorator

    return decorator(_func)
