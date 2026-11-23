"""Backwards-compatible shim; shared cycle orchestrator now lives in `curriculum.engine.cycle`."""
from curriculum.engine.cycle import *  # noqa: F401,F403
from curriculum.engine.cycle import main

if __name__ == "__main__":
    main()
