from fractions import Fraction


def output_rate(source: Fraction, mode: str, multiplier: float, target_fps: float) -> Fraction:
    if source <= 0:
        raise ValueError("Source frame rate must be positive.")
    if mode == "multiplier":
        rate = source * Fraction(str(multiplier))
    elif mode == "target_fps":
        rate = Fraction(str(target_fps))
    else:
        raise ValueError(f"Unknown frame rate mode: {mode}")
    if rate < source:
        raise ValueError("VFG only increases FPS. Use a resampling node to lower FPS.")
    if rate > 8 * source:
        raise ValueError("VFG supports up to 8x. Lower the target FPS or use two passes.")
    return rate


def output_count(count: int, ratio: Fraction) -> int:
    if count < 2 and ratio != 1:
        raise ValueError("VFG needs at least 2 frames.")
    return (count * ratio + Fraction(1, 2)) // 1


def source_position(index: int, ratio: Fraction, count: int) -> tuple[int, Fraction]:
    # Divide in integers, rounding only when passing the timestep to the SDK.
    left, remainder = divmod(index * ratio.denominator, ratio.numerator)
    if left >= count - 1:
        return count - 1, Fraction(0)
    return left, Fraction(remainder, ratio.numerator)
