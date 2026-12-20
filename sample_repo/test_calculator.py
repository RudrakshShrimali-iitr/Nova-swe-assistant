import unittest
from calculator import apply_discount, average, multiply


class TestCalculator(unittest.TestCase):
    def test_apply_discount(self):
        self.assertEqual(apply_discount(200.0, 25.0), 150.0)

    def test_average(self):
        self.assertEqual(average([10.0, 20.0, 30.0]), 20.0)

    def test_average_empty_raises(self):
        with self.assertRaises(ValueError):
            average([])

    def test_multiply(self):
        self.assertEqual(multiply(3, 4), 12)
        self.assertEqual(multiply(-2, 5), -10)
        self.assertEqual(multiply(0, 7), 0)
        self.assertEqual(multiply(2.5, 4.0), 10.0)


if __name__ == "__main__":
    unittest.main()
