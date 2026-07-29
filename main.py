#!/usr/bin/env python3
"""Talos entry point.  See `python main.py --help` or `python main.py studio`."""

import sys

from mini_tpu.cli import main

if __name__ == "__main__":
    sys.exit(main())
