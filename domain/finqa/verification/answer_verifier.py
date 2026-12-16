"""Independent, safe executor and answer verifier for FinQA programs."""

import math
import re

OPERATORS = {
    "add", "subtract", "multiply", "divide", "exp", "greater",
    "table_max", "table_min", "table_sum", "table_average",
}

STEP_PATTERN = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^()]*)\)")


class FinQAExecutionError(Exception):
    """Raised when a FinQA program cannot be safely executed."""


def parse_number(value):
    """Parse FinQA numeric arguments, constants, and percentages."""
    if isinstance(value, bool):
        raise FinQAExecutionError("Boolean values are not numeric arguments.")

    text = str(value).strip().replace(",", "").replace("$", "").strip()

    if not text:
        raise FinQAExecutionError("Empty numeric argument.")

    if text.startswith("const_"):
        constant = text[len("const_"):]
        if constant == "m1":
            constant = "-1"
        text = constant

    is_percentage = text.endswith("%")
    if is_percentage:
        text = text[:-1].strip()

    try:
        number = float(text)
    except ValueError:
        raise FinQAExecutionError(f"Invalid numeric argument: {value}")

    if not math.isfinite(number):
        raise FinQAExecutionError("Non-finite numeric argument.")

    if is_percentage:
        number /= 100.0

    return number


def parse_program(program):
    """Parse a linear FinQA program into (operator, arg1, arg2) steps."""
    if not isinstance(program, str) or not program.strip():
        raise FinQAExecutionError("Program must be a non-empty string.")

    matches = list(STEP_PATTERN.finditer(program))
    if not matches:
        raise FinQAExecutionError("No valid operations found in program.")

    # Ensure there is no malformed text between or around operations.
    remainder = STEP_PATTERN.sub("", program)
    if remainder.strip(" ,\t\n"):
        raise FinQAExecutionError("Malformed program structure.")

    steps = []

    for match in matches:
        operator = match.group(1)
        arguments = match.group(2)

        if operator not in OPERATORS:
            raise FinQAExecutionError(f"Unsupported operator: {operator}")

        if ", " in arguments:
            arg1, arg2 = arguments.split(", ", 1)
        elif "," in arguments:
            arg1, arg2 = arguments.split(",", 1)
            arg1 = arg1.strip()
            arg2 = arg2.strip()
        else:
            raise FinQAExecutionError(
                f"Operation {operator} must contain two arguments."
            )

        steps.append((operator, arg1.strip(), arg2.strip()))

    return steps


def resolve_argument(argument, results):
    """Resolve a numeric literal or an earlier intermediate result."""
    argument = argument.strip()

    if re.fullmatch(r"#\d+", argument):
        index = int(argument[1:])

        if index not in results:
            raise FinQAExecutionError(
                f"Invalid or forward intermediate reference: {argument}"
            )

        value = results[index]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FinQAExecutionError(
                f"Intermediate result {argument} is not numeric."
            )

        return float(value)

    return parse_number(argument)


def parse_table_cell(value):
    """Parse a FinQA table cell using the official suffix convention."""
    text = str(value).replace("$", "").strip()

    # FinQA tables may contain parenthetical annotations after a value.
    text = text.split("(")[0].strip()

    return parse_number(text)


def execute_program(program, table):
    """
    Execute a FinQA linear program.

    Returns:
        {
            "success": bool,
            "result": numeric/string/None,
            "error": str/None,
            "steps": list
        }
    """
    try:
        steps = parse_program(program)

        if not isinstance(table, list):
            raise FinQAExecutionError("Table must be a list of rows.")

        results = {}
        step_results = []

        for index, (operator, arg1, arg2) in enumerate(steps):

            if operator in {
                "add", "subtract", "multiply",
                "divide", "exp", "greater"
            }:
                left = resolve_argument(arg1, results)
                right = resolve_argument(arg2, results)

                if operator == "add":
                    result = left + right
                elif operator == "subtract":
                    result = left - right
                elif operator == "multiply":
                    result = left * right
                elif operator == "divide":
                    if right == 0:
                        raise FinQAExecutionError("Division by zero.")
                    result = left / right
                elif operator == "exp":
                    if abs(right) > 100:
                        raise FinQAExecutionError("Exponent exceeds safety limit.")
                    result = left ** right
                else:
                    result = "yes" if left > right else "no"

            else:
                # FinQA table operations use arg1 as the row label.
                matching_rows = [
                    row for row in table
                    if isinstance(row, list) and row and str(row[0]) == arg1
                ]

                if not matching_rows:
                    raise FinQAExecutionError(
                        f"Table row not found: {arg1}"
                    )

                if len(matching_rows) > 1:
                    raise FinQAExecutionError(
                        f"Ambiguous table row label: {arg1}"
                    )

                row = matching_rows[0]

                if len(row) < 2:
                    raise FinQAExecutionError(
                        f"Table row has no numeric cells: {arg1}"
                    )

                numbers = [parse_table_cell(cell) for cell in row[1:]]

                if operator == "table_max":
                    result = max(numbers)
                elif operator == "table_min":
                    result = min(numbers)
                elif operator == "table_sum":
                    result = sum(numbers)
                else:
                    result = sum(numbers) / len(numbers)

            if isinstance(result, (int, float)):
                if not math.isfinite(result):
                    raise FinQAExecutionError("Operation produced a non-finite result.")

            results[index] = result
            step_results.append({
                "step": index,
                "operator": operator,
                "result": result,
            })

        final_result = results[len(steps) - 1]

        if isinstance(final_result, (int, float)):
            final_result = round(final_result, 5)

        return {
            "success": True,
            "result": final_result,
            "error": None,
            "steps": step_results,
        }

    except (FinQAExecutionError, ArithmeticError, OverflowError, ValueError) as exc:
        return {
            "success": False,
            "result": None,
            "error": str(exc),
            "steps": [],
        }


def verify_answer(predicted, expected, tolerance=0.0001):
    """Compare numeric answers with tolerance and yes/no answers exactly."""
    if tolerance < 0:
        return False

    if predicted is None or expected is None:
        return False

    predicted_text = str(predicted).strip().lower()
    expected_text = str(expected).strip().lower()

    if predicted_text in {"yes", "no"} or expected_text in {"yes", "no"}:
        return predicted_text == expected_text

    try:
        predicted_number = parse_number(predicted)
        expected_number = parse_number(expected)
    except FinQAExecutionError:
        return predicted_text == expected_text

    return abs(predicted_number - expected_number) <= tolerance


def verify_program(program, table, expected, tolerance=0.0001):
    """Execute a program and verify its result against an expected answer."""
    execution = execute_program(program, table)

    if not execution["success"]:
        return {
            "success": False,
            "correct": False,
            "predicted": None,
            "expected": expected,
            "error": execution["error"],
            "steps": [],
        }

    predicted = execution["result"]

    return {
        "success": True,
        "correct": verify_answer(predicted, expected, tolerance),
        "predicted": predicted,
        "expected": expected,
        "error": None,
        "steps": execution["steps"],
    }
