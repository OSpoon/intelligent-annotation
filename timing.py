import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def timing_logger(operation_name: str) -> Callable[..., Any]:
    """
    Aspect-oriented programming (AOP) decorator for automatic timing and logging.

    This decorator implements cross-cutting concerns by automatically measuring
    and logging the execution time of any function it decorates. It follows the
    decorator pattern and aspect-oriented programming principles to separate
    timing logic from business logic.

    Args:
        operation_name: Human-readable description of the operation being timed.
                       This will appear in log messages as:
                       "Starting {operation_name}..." and
                       "{operation_name} completed in X.XXs"

    Returns:
        A decorator function that wraps the target function with timing logic.

    Example:
        >>> @timing_logger("database query")
        ... def fetch_users():
        ...     # your database code
        ...     return users

        >>> fetch_users()
        INFO:timing:Starting database query...
        INFO:timing:database query completed in 0.45s

    Note:
        - Uses functools.wraps to preserve the original function's metadata
        - Logging is done at INFO level
        - Time precision is 2 decimal places (hundredths of a second)
        - Does not catch or suppress exceptions from the wrapped function
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            logger.info(f"Starting {operation_name}...")
            t_start = time.time()
            result = func(*args, **kwargs)
            t_elapsed = time.time() - t_start
            logger.info(f"{operation_name} completed in {t_elapsed:.2f}s")
            return result

        return wrapper

    return decorator
