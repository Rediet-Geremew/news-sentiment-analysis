import pytest

def test_sample():
    assert True == True

def test_imports():
    import pandas as pd
    import numpy as np
    assert pd is not None
    assert np is not None
