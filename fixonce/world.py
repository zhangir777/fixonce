"""Parcelly: a fictional shipping product with real-looking faults.

It gives agents tools to look around and to apply fixes, and it knows the true cause of every
ticket. So "resolved" means the health check passed, not that the model said so.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"

ACTIONS = {
    "clear_label_cache": "Throw away cached label renders for the account",
    "set_printer_profile": "Match the printer profile to the detected printer resolution",
    "resync_webhook_secret": "Copy the current signing secret to the shop's webhook endpoint",
    "reissue_signing_key": "Create a new asymmetric signing key and register it with the shop",
    "refresh_carrier_token": "Renew the OAuth token of a connected carrier",
    "merge_subscriptions": "Merge duplicate subscriptions and refund the overlap",
    "set_warehouse_timezone": "Set the warehouse timezone from its address",
    "enable_chunked_export": "Split large exports into parts",
    "rebuild_search_index": "Rebuild the order search index",
    "reset_user_sessions": "Sign all users of the account out",
    "raise_api_quota": "Raise the API rate limit of the account",
}

DIAGNOSTICS = {
    "check_logs": "Recent error logs of the account",
    "check_integrations": "State of connected shops, carriers and messaging providers",
    "check_settings": "Account, warehouse and printer settings with recent changes",
    "check_billing": "Subscriptions, invoices and payments",
}

QUIET = {
    "check_logs": "No errors in the last 24 hours. 3 slow-request warnings (normal).",
    "check_integrations": "Shop: connected. Carriers: connected. Messaging: connected.",
    "check_settings": "No setting was changed in the last 14 days.",
    "check_billing": "1 active subscription. Last invoice paid.",
}


@dataclass
class Issue:
    action: str  # "name" or "runbook:RB-000"
    findings: dict[str, str]
    human_note: str = ""  # what a human specialist would say after an escalation


ISSUES = {
    "blank_labels": Issue(
        "clear_label_cache",
        {
            "check_settings": "Label template edited 2 hours ago. Printer profile: 203 dpi, "
            "detected printer: 203 dpi.",
            "check_logs": "WARN label-render: served cached render older than the template version",
        },
    ),
    "blank_labels_printer": Issue(
        "set_printer_profile",
        {
            "check_settings": "Label template: not edited in 90 days. Printer profile: 300 dpi, "
            "detected printer: 203 dpi (changed 1 day ago).",
        },
    ),
    "webhook_signature": Issue(
        "resync_webhook_secret",
        {
            "check_logs": "ERROR webhook delivery: 401 from shop, signature mismatch (x214)",
            "check_integrations": "Shop: connected, webhook signing: shared secret, rotated "
            "yesterday, endpoint still holds the previous secret.",
        },
    ),
    "webhook_signature_v5": Issue(
        "reissue_signing_key",
        {
            "check_logs": "ERROR webhook delivery: 401 from shop, signature mismatch (x98)",
            "check_integrations": "Shop: connected, webhook signing: asymmetric keys (since "
            "release 5.0), no valid key registered at the endpoint.",
        },
    ),
    "carrier_token": Issue(
        "refresh_carrier_token",
        {
            "check_integrations": "Shop: connected. Carrier NordPost: token expired 5 hours ago.",
            "check_logs": "ERROR rates: carrier NordPost answered 403",
        },
    ),
    "stock_sync": Issue(
        "runbook:RB-121",
        {"check_logs": "WARN inventory-sync: 0 rows applied for 9 hours, state LOCK-7"},
        "LOCK-7 is a lock left behind by a crashed import. "
        "Runbook RB-121 removes it and restarts the sync.",
    ),
    "double_charge": Issue(
        "merge_subscriptions",
        {
            "check_billing": "2 active subscriptions (Starter, Pro). Both invoiced this month. "
            "The plan change did not close Starter.",
        },
    ),
    "pickup_day": Issue(
        "set_warehouse_timezone",
        {
            "check_settings": "Warehouse address: Almaty. Warehouse timezone: UTC (default). "
            "Pickup cutoff: 15:00.",
        },
    ),
    "sms_missing": Issue(
        "runbook:RB-508",
        {
            "check_integrations": "Shop: connected. Messaging: connected, delivery rate to KZ 0%, "
            "operator answer: reject 34.",
        },
        "Reject 34 means that our sender ID is not registered in Kazakhstan. "
        "Runbook RB-508 switches the account to the registered sender.",
    ),
    "export_timeout": Issue(
        "enable_chunked_export",
        {
            "check_logs": "ERROR export-worker: killed, memory limit reached at 61,000 rows (x4)",
        },
    ),
    # a runbook is not in the action catalog: agents learn it from a specialist, once
    "customs_code": Issue(
        "runbook:RB-417",
        {"check_logs": "ERROR customs: carrier rejected the form with code C-88 (undocumented)"},
        "C-88 means the customs profile still uses the old 6-digit tariff table. "
        "Runbook RB-417 loads the 10-digit table and resubmits the forms.",
    ),
    "stuck_status": Issue(
        "runbook:RB-233",
        {"check_logs": "INFO tracking: gap in the event sequence, 44 events missing. No errors."},
        "The tracking stream lost a batch. Runbook RB-233 replays the missing events.",
    ),
}


@dataclass
class Ticket:
    id: str
    issue: str  # ground truth: never shown to an agent
    channel: str
    customer: str
    text: str


def load_tickets() -> list[Ticket]:
    return [Ticket(**t) for t in json.loads((DATA / "tickets.json").read_text("utf-8"))]


def search_docs(query: str) -> str:
    """Help-center articles. They describe features, not the faults behind the tickets."""
    terms = set(re.findall(r"[a-z]{4,}", query.lower()))
    best, best_score = "", 0
    for path in sorted((DATA / "kb").glob("*.md")):
        text = path.read_text("utf-8")
        score = len(terms & set(re.findall(r"[a-z]{4,}", text.lower())))
        if score > best_score:
            best, best_score = text, score
    return best or "No article found."


class Environment:
    """One ticket's view of the product."""

    def __init__(self, ticket: Ticket):
        self._issue = ISSUES[ticket.issue]
        self.resolved = False
        self.failed_actions: list[str] = []

    def diagnose(self, tool: str) -> str:
        return self._issue.findings.get(tool, QUIET[tool])

    def apply(self, action: str) -> str:
        if not action.startswith("runbook:") and action not in ACTIONS:
            return f"Unknown action {action}. Nothing was changed."
        if action == self._issue.action:
            self.resolved = True
            return "Applied. Health check: PASSING."
        self.failed_actions.append(action)
        if action == "resync_webhook_secret" and self._issue is ISSUES["webhook_signature_v5"]:
            return "RETIRED: shared webhook secrets were removed in release 5.0. Nothing changed."
        return "Applied. Health check: STILL FAILING. The change was rolled back."
