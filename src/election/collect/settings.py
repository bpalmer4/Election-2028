"""Settings from automated/.env, read by explicit path.

decouple's default `config` looks for .env by walking up from the calling module's
folder. From src/election/collect that walk never reaches automated/.env, and email
would silently stop. Environment variables still take precedence over the file.
"""

from decouple import Config, RepositoryEmpty, RepositoryEnv

from election import paths

_config = Config(RepositoryEnv(str(paths.ENV_FILE)) if paths.ENV_FILE.exists() else RepositoryEmpty())


def get_str(key: str, default: str) -> str:
    """Return a string setting."""
    value = _config(key, default=default)
    if not isinstance(value, str):
        raise TypeError(f"{key}: expected a string, got {type(value).__name__}")
    return value


def get_int(key: str, default: int) -> int:
    """Return an integer setting."""
    value = _config(key, default=default, cast=int)
    if not isinstance(value, int):
        raise TypeError(f"{key}: expected an int, got {type(value).__name__}")
    return value


def get_float(key: str, default: float) -> float:
    """Return a float setting."""
    value = _config(key, default=default, cast=float)
    if not isinstance(value, float):
        raise TypeError(f"{key}: expected a float, got {type(value).__name__}")
    return value
