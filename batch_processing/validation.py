

def validate_positive_int(value: int) -> int:
    """Validate and return a positive integer."""

    # Reject non-integer inputs, including booleans.
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("value must be an integer")

    # Reject zero and negative integers.
    if (value <= 0):
        raise ValueError("value is less than or equal to 0")

    # Return the validated integer.
    return value