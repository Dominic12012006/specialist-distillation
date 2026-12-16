import ast
import math
import operator


MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 10

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed.")
        return node.value

    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)

        if operator_type not in OPERATORS:
            raise ValueError("Unsupported arithmetic operator.")

        left = _evaluate(node.left)
        right = _evaluate(node.right)

        if operator_type is ast.Pow and abs(right) > MAX_EXPONENT:
            raise ValueError("Exponent exceeds the allowed limit.")

        result = OPERATORS[operator_type](left, right)

        if isinstance(result, complex) or not math.isfinite(result):
            raise ValueError("Result is not a finite real number.")

        return result

    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)

        if operator_type not in UNARY_OPERATORS:
            raise ValueError("Unsupported unary operator.")

        return UNARY_OPERATORS[operator_type](_evaluate(node.operand))

    raise ValueError("Expression contains unsupported syntax.")


def calculate(expression: str) -> dict:
    """Safely evaluate a basic arithmetic expression."""

    if not isinstance(expression, str):
        return {"success": False, "error": "Expression must be a string."}

    expression = expression.strip()

    if not expression:
        return {"success": False, "error": "Expression cannot be empty."}

    if len(expression) > MAX_EXPRESSION_LENGTH:
        return {"success": False, "error": "Expression is too long."}

    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate(tree)

        return {
            "success": True,
            "expression": expression,
            "result": result,
        }

    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return {
            "success": False,
            "expression": expression,
            "error": str(exc),
        }
