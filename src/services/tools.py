import random
import time
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from src.config import ErrorClass, ToolName, settings
from src.schemas import ApplyLeaveArgs, FetchPayslipArgs, LeaveBalanceArgs, ToolResult

_BACKOFF_BASE_SECONDS = 0.5


class RecoverableToolError(Exception):
    """Transient failure worth retrying (e.g. upstream 503 / timeout)."""


class UnrecoverableToolError(Exception):
    """Permanent failure retrying won't fix (e.g. insufficient balance)."""


# --- mock HR backend for the single demo user (stands in for a real HR API) ---
_ACCOUNT = {"annual_leave": 18, "sick_leave": 7}


def _leave_balance(args: LeaveBalanceArgs) -> dict:
    return {
        "annual_leave_remaining": _ACCOUNT["annual_leave"],
        "sick_leave_remaining": _ACCOUNT["sick_leave"],
    }


def _apply_leave(args: ApplyLeaveArgs) -> dict:
    if args.days > _ACCOUNT["annual_leave"]:
        raise UnrecoverableToolError(
            f"only {_ACCOUNT['annual_leave']} day(s) of annual leave remain, "
            f"but {args.days} were requested"
        )
    _ACCOUNT["annual_leave"] -= args.days
    return {
        "status": "approved",
        "start_date": args.start_date,
        "days": args.days,
        "confirmation_id": f"LV-{args.start_date}-{args.days}d",
        "annual_leave_remaining": _ACCOUNT["annual_leave"],
    }


def _fetch_payslip(args: FetchPayslipArgs) -> dict:
    return {
        "month": args.month,
        "gross": 5000,
        "net": 3800,
        "currency": "USD",
        "url": f"https://hr.example.com/payslips/{args.month}",
    }


# registry: the single place defining the tool surface (arg schema + backend fn).
_TOOLS: dict[ToolName, tuple[type[BaseModel], Callable[..., dict]]] = {
    ToolName.LEAVE_BALANCE: (LeaveBalanceArgs, _leave_balance),
    ToolName.APPLY_LEAVE: (ApplyLeaveArgs, _apply_leave),
    ToolName.FETCH_PAYSLIP: (FetchPayslipArgs, _fetch_payslip),
}

_DESCRIPTIONS: dict[ToolName, str] = {
    ToolName.LEAVE_BALANCE: "Get the user's remaining annual and sick leave balance.",
    ToolName.APPLY_LEAVE: "Book annual leave starting on a date for a number of days.",
    ToolName.FETCH_PAYSLIP: "Fetch the user's payslip for a given month (YYYY-MM).",
}


def openai_tools() -> list[dict]:
    """OpenAI-style function-calling schemas, derived from the arg models (single source)."""
    return [
        {
            "type": "function",
            "function": {
                "name": name.value,
                "description": _DESCRIPTIONS[name],
                "parameters": model.model_json_schema(),
            },
        }
        for name, (model, _) in _TOOLS.items()
    ]


def execute(
    tool_name: ToolName,
    raw_args: dict,
    *,
    max_retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolResult:
    """Validate args, call the tool, and retry transient failures with exponential backoff.

    Unrecoverable errors (bad args, insufficient balance) return immediately; recoverable
    ones retry up to max_retries before giving up."""
    args_model, fn = _TOOLS[tool_name]
    try:
        args = args_model(**raw_args)
    except ValidationError as exc:
        reasons = "; ".join(e["msg"] for e in exc.errors())
        return ToolResult(
            tool=tool_name,
            ok=False,
            error=f"invalid arguments: {reasons}",
            error_class=ErrorClass.UNRECOVERABLE,
        )

    for attempt in range(max_retries + 1):
        try:
            if random.random() < settings.tool_failure_rate:
                raise RecoverableToolError("simulated transient upstream failure")
            return ToolResult(tool=tool_name, ok=True, data=fn(args), attempts=attempt + 1)
        except UnrecoverableToolError as exc:
            return ToolResult(
                tool=tool_name,
                ok=False,
                error=str(exc),
                error_class=ErrorClass.UNRECOVERABLE,
                attempts=attempt + 1,
            )
        except RecoverableToolError as exc:
            if attempt == max_retries:
                return ToolResult(
                    tool=tool_name,
                    ok=False,
                    error=str(exc),
                    error_class=ErrorClass.RECOVERABLE,
                    attempts=attempt + 1,
                )
            sleep(_BACKOFF_BASE_SECONDS * (2**attempt))
    raise AssertionError("unreachable: retry loop always returns")
