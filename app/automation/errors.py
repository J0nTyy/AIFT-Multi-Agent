"""Lightweight automation errors shared by REST, MCP, and the run manager."""

DEFAULT_MAX_CONCURRENT_RUNS = 2


class AutomationCapacityError(RuntimeError):
    """Raised when all configured automation worker slots are occupied."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(
            f"Automation capacity reached ({limit} concurrent runs). "
            "Wait for an active run to finish before starting another."
        )
