import unittest

from domain.finqa.tools.calculate import calculate


class TestCalculate(unittest.TestCase):

    def test_addition(self):
        self.assertEqual(calculate("10 + 5")["result"], 15)

    def test_percentage(self):
        result = calculate("(150 - 120) / 120 * 100")
        self.assertAlmostEqual(result["result"], 25.0)

    def test_parentheses(self):
        self.assertEqual(calculate("(10 + 5) * 2")["result"], 30)

    def test_negative_numbers(self):
        self.assertEqual(calculate("-10 + 5")["result"], -5)

    def test_division_by_zero(self):
        self.assertFalse(calculate("10 / 0")["success"])

    def test_rejects_python_code(self):
        self.assertFalse(calculate("__import__('os').system('ls')")["success"])

    def test_rejects_variables(self):
        self.assertFalse(calculate("revenue * 2")["success"])

    def test_rejects_large_exponent(self):
        self.assertFalse(calculate("2 ** 100")["success"])

    def test_empty_expression(self):
        self.assertFalse(calculate("")["success"])


if __name__ == "__main__":
    unittest.main()
