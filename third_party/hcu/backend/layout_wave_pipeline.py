"""Legacy entry point, including the historical file location checked by replay drivers."""

from .layout_opt import pipeline as _pipeline
from .layout_opt.pipeline import compile_wave, _freeze_pool, _ttgir_members


def __getattr__(name):
    return getattr(_pipeline, name)
