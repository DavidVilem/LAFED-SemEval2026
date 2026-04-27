#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/train_model.py
======================

Thin CLI wrapper around `lafed.models.train.main`.

Equivalent to:

    python -m lafed.models.train --train_features ... --test_features ...
"""

from lafed.models.train import main


if __name__ == "__main__":
    main()
