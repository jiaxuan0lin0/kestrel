"""The name of an object at a size, used for target sets, distance grids and tables."""


def scale_text(scale: float) -> str:
    """Two decimals when they are exact (float32 sizes included), otherwise as many as needed, at most six."""
    text = f"{scale:.2f}"
    return text if abs(float(text) - scale) < 5e-7 else f"{scale:.6f}".rstrip("0")


def object_key(name: str, scale: float) -> str:
    return f"{name}_s{scale_text(float(scale))}"
