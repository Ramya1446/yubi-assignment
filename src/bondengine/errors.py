"""Typed errors. Every rejection carries a machine-readable code so callers can
route failures (bad term sheet vs. bad market data vs. numerical failure)."""


class BondEngineError(Exception):
    code = "ENGINE_ERROR"

    def __init__(self, message: str, *, field: str | None = None):
        super().__init__(message)
        self.field = field


class TermSheetError(BondEngineError):
    code = "INVALID_TERM_SHEET"


class ScheduleError(BondEngineError):
    code = "INVALID_SCHEDULE"


class MarketDataError(BondEngineError):
    code = "INVALID_MARKET_DATA"


class ConvergenceError(BondEngineError):
    code = "NO_CONVERGENCE"
