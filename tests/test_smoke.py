from PIL import Image
import numpy as np
import pandas as pd
import matplotlib
from sklearn.cluster import KMeans


def test_required_libraries_are_available():
    assert Image.new('L', (10, 10), 255).mode == 'L'
    assert np.array([1, 2, 3]).sum() == 6
    assert pd.DataFrame({'x': [1, 2]}).shape == (2, 1)
    assert matplotlib is not None
    assert KMeans is not None
