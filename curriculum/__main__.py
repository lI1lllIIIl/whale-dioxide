"""Allow invoking the unified curriculum manager via `python -m curriculum`."""
import sys
from .manager import main

if __name__ == '__main__':
    raise SystemExit(main())
