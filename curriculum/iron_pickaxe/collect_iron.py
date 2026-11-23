"""Backwards-compatible shim; shared collector now lives in `curriculum.engine.collect`."""
from curriculum.engine.collect import *  # noqa: F401,F403
from curriculum.engine.collect import main

if __name__ == "__main__":
    main()
