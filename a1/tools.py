"""Tool execution for A1, built on the existing tested FinQA tools.

``ToolSession`` binds one FinQA report to the two tools. The model can only
supply ``query`` / ``expression``; the report is never an argument, so a model
cannot read the report except through search_report.
"""

from domain.finqa.tools import execute_tool

from a1.protocol import ALLOWED_ARGUMENTS, TOOL_NAMES, format_observation

MAX_QUERY_CHARS = 300
SEARCH_TOP_K = 5


class ToolSession:
    def __init__(self, record):
        report = record["report"]
        self.pre_text = report.get("pre_text", [])
        self.post_text = report.get("post_text", [])
        self.table = report.get("table", [])
        header = self.table[0] if self.table and isinstance(self.table[0], list) else []
        header_cells = [str(cell).strip() for cell in header if str(cell).strip()]
        self.header = " | ".join(header_cells) if header_cells else None

    def validate(self, name, arguments):
        """Return an error_type string, or None if the call is well-formed."""
        if name not in TOOL_NAMES:
            return "unknown_tool"
        if not isinstance(arguments, dict):
            return "bad_arguments"
        allowed = ALLOWED_ARGUMENTS[name]
        if set(arguments) != set(allowed):
            return "bad_arguments"
        value = arguments[allowed[0]]
        if not isinstance(value, str) or not value.strip():
            return "bad_arguments"
        if name == "search_report" and len(value) > MAX_QUERY_CHARS:
            return "bad_arguments"
        return None

    def execute(self, name, arguments):
        """Run a tool call.

        Returns dict(success, error_type, raw, observation). ``raw`` is the
        underlying tool result; ``observation`` is the string shown to the model.
        """
        error_type = self.validate(name, arguments)
        if error_type:
            detail = {
                "unknown_tool": f"Unknown tool: {name}",
                "bad_arguments": (
                    f"Invalid arguments for {name}; expected exactly {list(ALLOWED_ARGUMENTS.get(name, []))} "
                    "with a non-empty string."
                ),
            }[error_type]
            raw = {"success": False, "error": detail}
            return {"success": False, "error_type": error_type, "raw": raw,
                    "observation": format_observation(name, raw)}

        if name == "search_report":
            call_arguments = {
                "query": arguments["query"],
                "top_k": SEARCH_TOP_K,
                "pre_text": self.pre_text,
                "table": self.table,
                "post_text": self.post_text,
            }
        else:
            call_arguments = {"expression": arguments["expression"]}

        raw = execute_tool(name, call_arguments)
        success = bool(raw.get("success"))
        return {
            "success": success,
            "error_type": None if success else "execution_error",
            "raw": raw,
            "observation": format_observation(name, raw, header=self.header),
        }
