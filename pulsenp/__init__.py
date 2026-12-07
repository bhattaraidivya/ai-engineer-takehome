"""Deterministic, zero-provider-call reply engine for Pulse Fitness Nepal."""

__all__ = ["Engine", "respond"]


def __getattr__(name):
    # Lazy import so submodules (text, nlu, kb, answer) can be used and tested
    # independently of the orchestrator.
    if name in __all__:
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)
