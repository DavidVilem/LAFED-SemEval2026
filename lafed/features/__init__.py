"""
lafed.features
==============

Feature extraction modules for LAFED.

Modules
-------
- base         : Base features (~169) - whitespace, structure, vocabulary, naming.
- stylometric  : Stylometric add-on - char-level entropy, micro-patterns, forensics.
- proxy        : Perplexity/burstiness proxies - n-gram uniqueness, local entropy.
- pipeline     : Orchestrator that combines the three families.

Public API
----------
The most common entry points are:

    from lafed.features.base        import extract_features        as extract_base
    from lafed.features.stylometric import extract_v7_features     as extract_stylometric
    from lafed.features.proxy       import extract_v8_features     as extract_proxy
    from lafed.features.pipeline    import compute_all_features
"""
