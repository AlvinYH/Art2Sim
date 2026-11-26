"""Pipeline package entrypoint."""

__version__ = "0.1.0"


def run_reconstruction(*args, **kwargs):
    from .hoi_reconstructor import run_reconstruction as _run_reconstruction

    return _run_reconstruction(*args, **kwargs)


__all__ = [
    "run_reconstruction",
]
