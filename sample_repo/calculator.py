"""Tiny sample module with an intentional bug for testing Nova Phase 1."""


def apply_discount(price: float, percent: float) -> float:
    """Return the discounted price.

    BUG: subtracts raw percent instead of percentage of price.
    """
    if price < 0 or not (0 <= percent <= 100):
        raise ValueError("Invalid price or discount percent")
    return round(price * (1.0 - percent / 100.0), 2)


def average(numbers: list[float]) -> float:
    """Return the arithmetic mean of numbers."""
    if not numbers:
        raise ValueError("numbers must not be empty")
    return sum(numbers) / len(numbers)


def multiply(a, b):
    """Return the product of a and b."""
    return a * b
