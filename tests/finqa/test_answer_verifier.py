import unittest

from domain.finqa.verification.answer_verifier import (
    execute_program,
    verify_answer,
    verify_program,
)


class TestFinQAExecutor(unittest.TestCase):

    def test_add(self):
        result = execute_program("add(100, 50)", [])
        self.assertTrue(result["success"])
        self.assertEqual(result["result"], 150)

    def test_subtract(self):
        result = execute_program("subtract(100, 30)", [])
        self.assertEqual(result["result"], 70)

    def test_multiply(self):
        result = execute_program("multiply(12, 5)", [])
        self.assertEqual(result["result"], 60)

    def test_divide(self):
        result = execute_program("divide(100, 4)", [])
        self.assertEqual(result["result"], 25)

    def test_exp(self):
        result = execute_program("exp(2, 3)", [])
        self.assertEqual(result["result"], 8)

    def test_greater_yes(self):
        result = execute_program("greater(10, 5)", [])
        self.assertEqual(result["result"], "yes")

    def test_greater_no(self):
        result = execute_program("greater(5, 10)", [])
        self.assertEqual(result["result"], "no")

    def test_intermediate_reference(self):
        program = "subtract(100, 40), divide(#0, 2)"
        result = execute_program(program, [])
        self.assertEqual(result["result"], 30)

    def test_percentage(self):
        result = execute_program("multiply(200, 15%)", [])
        self.assertEqual(result["result"], 30)

    def test_constants(self):
        result = execute_program("multiply(10, const_1000)", [])
        self.assertEqual(result["result"], 10000)

    def test_negative_constant(self):
        result = execute_program("multiply(10, const_m1)", [])
        self.assertEqual(result["result"], -10)

    def test_table_sum(self):
        table = [
            ["Revenue", "100", "200", "300"]
        ]
        result = execute_program("table_sum(Revenue, 0)", table)
        self.assertEqual(result["result"], 600)

    def test_table_average(self):
        table = [
            ["Revenue", "100", "200", "300"]
        ]
        result = execute_program("table_average(Revenue, 0)", table)
        self.assertEqual(result["result"], 200)

    def test_table_max(self):
        table = [
            ["Revenue", "100", "200", "300"]
        ]
        result = execute_program("table_max(Revenue, 0)", table)
        self.assertEqual(result["result"], 300)

    def test_table_min(self):
        table = [
            ["Revenue", "100", "200", "300"]
        ]
        result = execute_program("table_min(Revenue, 0)", table)
        self.assertEqual(result["result"], 100)

    def test_table_parenthetical_negative(self):
        table = [
            ["Debt", "$ 100", "$ -23158 ( 23158 )"]
        ]
        result = execute_program("table_min(Debt, 0)", table)
        self.assertEqual(result["result"], -23158)

    def test_division_by_zero(self):
        result = execute_program("divide(10, 0)", [])
        self.assertFalse(result["success"])

    def test_invalid_operator(self):
        result = execute_program("unknown(10, 5)", [])
        self.assertFalse(result["success"])

    def test_invalid_reference(self):
        result = execute_program("add(#5, 10)", [])
        self.assertFalse(result["success"])

    def test_forward_reference(self):
        result = execute_program(
            "add(#1, 10), multiply(2, 3)",
            []
        )
        self.assertFalse(result["success"])

    def test_verify_numeric_answer(self):
        self.assertTrue(verify_answer(100.00001, 100, 0.0001))

    def test_verify_wrong_numeric_answer(self):
        self.assertFalse(verify_answer(110, 100, 0.0001))

    def test_verify_boolean_answer(self):
        self.assertTrue(verify_answer("yes", "yes"))
        self.assertFalse(verify_answer("yes", "no"))

    def test_verify_complete_program(self):
        result = verify_program(
            "divide(100, 4)",
            [],
            expected=25
        )
        self.assertTrue(result["success"])
        self.assertTrue(result["correct"])

    def test_verify_failed_program(self):
        result = verify_program(
            "divide(100, 0)",
            [],
            expected=25
        )
        self.assertFalse(result["success"])
        self.assertFalse(result["correct"])


if __name__ == "__main__":
    unittest.main()


def test_duplicate_table_row_label_uses_last_occurrence():
    table = [
        ["total tdrs", "1000", "2000"],
        ["other row", "10", "20"],
        ["total tdrs", "3000", "2598"],
    ]

    result = execute_program(
        "table_average(total tdrs, none)",
        table,
    )

    assert result["success"] is True
    assert result["result"] == 2799.0
