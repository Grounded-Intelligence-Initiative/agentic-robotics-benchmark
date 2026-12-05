"""Review directories are frozen artifacts, not private-runtime test modules.

Their public-runtime self-tests run separately; test_ordinary_controller.py
executes the frozen artifact through the real isolated controller boundary.
"""
collect_ignore = ['review']
