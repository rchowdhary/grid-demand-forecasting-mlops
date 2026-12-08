import pytest

from batch_processing.validation import validate_positive_int


def test_validate_positive_int_accepts_positive_integer():
    result = validate_positive_int(5)
    assert result == 5


def test_validate_positive_int_rejects_zero():
    with pytest.raises(ValueError):
        validate_positive_int(0)


def test_validate_positive_int_rejects_string():
    with pytest.raises(TypeError):
        validate_positive_int("hello")


@pytest.mark.parametrize("value", [-1, -3, -10])
def test_validate_positive_int_rejects_negative_integer(value):
    with pytest.raises(ValueError):
        validate_positive_int(value)


def test_validate_positive_int_rejects_booleans():
    with pytest.raises(TypeError):
        validate_positive_int(True)

    with pytest.raises(TypeError):
        validate_positive_int(False)
