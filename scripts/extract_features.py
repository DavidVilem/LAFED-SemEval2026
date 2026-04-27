#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/extract_features.py
===========================

Thin CLI wrapper around `lafed.features.pipeline.main`.

This exists so users can run:

    python scripts/extract_features.py --input ... --output ...

without having to remember the `python -m lafed.features.pipeline` syntax.
Both work; this is just a convenience.
"""

from lafed.features.pipeline import main


if __name__ == "__main__":
    main()
