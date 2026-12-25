"""B2 registers its arm in the shared ``a1.experiments.ARMS`` registry at runtime; keep that from leaking between tests."""
import copy

import pytest

from a1 import experiments as X


@pytest.fixture(autouse=True)
def _restore_arm_registry():
    saved = copy.deepcopy(X.ARMS)
    yield
    X.ARMS.clear()
    X.ARMS.update(saved)
