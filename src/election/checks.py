"""Run-time checks that, unlike assert, survive python -O."""


def ensure(condition: object, message: str = "Check failed") -> None:
    """Raise AssertionError with `message` when `condition` is falsy."""
    if not condition:
        raise AssertionError(message)
