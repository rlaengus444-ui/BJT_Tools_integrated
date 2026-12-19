"""Keep Tcl finalizers on the main thread between independent test windows."""
import gc
import sys

import pytest


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    yield
    # Teardown itself still holds fixture values via item.funcargs. Wait for
    # the test protocol to release them before collecting their widget cycles.
    if 'tkinter' in sys.modules and any(
        mod in item.module.__dict__ for mod in ('SuiteApp', 'tk', 'create_root', 'tkinter')
    ):
        gc.collect()
