"""Resolve imports for pinned benchmarks written before the source move."""

import builtins
from importlib import import_module


def historical_builtins(aliases):
    def import_with_alias(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in aliases:
            return import_module(aliases[name])
        return builtins.__import__(name, globals, locals, fromlist, level)

    return vars(builtins) | {"__import__": import_with_alias}
