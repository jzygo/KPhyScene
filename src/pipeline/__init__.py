"""End-to-end multi-view reconstruction and Isaac Sim rendering pipeline."""

__all__ = ["CoarseObjectFrame"]


def __getattr__(name):
    # Render setup runs in Isaac's Python before SimulationApp is started.
    # Do not eagerly import the training stack (torch) for these utilities.
    if name == "CoarseObjectFrame":
        from pipeline.artifacts.coordinates import CoarseObjectFrame

        return CoarseObjectFrame
    raise AttributeError(name)
