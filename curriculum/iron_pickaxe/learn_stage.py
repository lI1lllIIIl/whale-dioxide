"""Backwards-compatible shim; shared PPO learner now lives in `curriculum.engine.learn`."""
from curriculum.engine.learn import *  # noqa: F401,F403
from curriculum.engine.learn import main

if __name__ == "__main__":
    main()
