# Allow "python3 -m v2sl ..." from the tools/ directory.

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
