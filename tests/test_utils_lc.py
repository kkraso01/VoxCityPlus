import numpy as np

from voxcity.utils.lc import convert_land_cover_array, get_land_cover_classes


def test_convert_land_cover_array_matches_vectorized_mapping():
    land_cover_classes = get_land_cover_classes("OpenStreetMap")
    class_names = list(land_cover_classes.values())
    class_to_int = {name: i for i, name in enumerate(class_names)}

    rng = np.random.default_rng(42)
    choices = np.array(class_names + ["Unknown"], dtype=object)
    sample = rng.choice(choices, size=(20, 30))

    expected = np.vectorize(lambda x: class_to_int.get(x, -1))(sample)
    result = convert_land_cover_array(sample, land_cover_classes)

    assert np.array_equal(result, expected)
