from domain.finqa.tools.calculate import calculate
from domain.finqa.tools.search_report import search_report

TOOL_REGISTRY = {
    "calculate": calculate,
    "search_report": search_report,
}


def execute_tool(name, arguments):
    """Execute a registered FinQA tool with structured error handling."""

    if name not in TOOL_REGISTRY:
        return {
            "success": False,
            "error": f"Unknown tool: {name}",
        }

    if not isinstance(arguments, dict):
        return {
            "success": False,
            "error": "Tool arguments must be a dictionary.",
        }

    try:
        return TOOL_REGISTRY[name](**arguments)
    except TypeError as exc:
        return {
            "success": False,
            "error": f"Invalid tool arguments: {exc}",
        }
