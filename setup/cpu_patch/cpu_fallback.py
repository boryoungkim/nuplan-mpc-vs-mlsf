"""CPU fallback for machines without an NVIDIA GPU. Installed into the venv by setup/setup_env.sh --cpu (a .pth file imports it).

Why: scripts/run_pilot.py builds PC-Diffuser with device="cuda". That file is frozen by the registration, so it is
not edited. When the machine has no usable GPU, this module changes that one argument to "cpu" at the moment
DiffusionPlanner is constructed, and prints one line to stderr. Nothing else is changed; MPC (pred2plan) runs on
the CPU anyway.

Turn it off with CPU_FALLBACK=0.
"""
import importlib.abc
import importlib.util
import os
import sys

TARGET = "diffusion_planner.planner.planner"


def _patch(module):
    cls = module.DiffusionPlanner
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        import torch
        if kwargs.get("device") == "cuda" and not torch.cuda.is_available():
            kwargs["device"] = "cpu"
            print("[cpu_fallback] no GPU: PC-Diffuser device cuda -> cpu", file=sys.stderr, flush=True)
        orig(self, *args, **kwargs)

    cls.__init__ = __init__


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        exec_orig = spec.loader.exec_module

        def exec_module(module):
            exec_orig(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("CPU_FALLBACK", "1") != "0":
    sys.meta_path.insert(0, _Finder())
