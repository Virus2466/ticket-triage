"""Deterministic synthetic dataset generator for the Support Ticket Triage project.

Generates a 1,200-row CSV at ``data/tickets.csv`` containing:
- Realistic support tickets across 5 core teams (billing, auth, bugs, shipping, account)
  plus 6 rows of a rare class (legal) to exercise min_class_count < 10 merging.
- Severity-correlated priority labels (low, medium, high, urgent) with controlled
  noise and ambiguous tickets so calibration, needs_review, and error analysis are meaningful.
- Embedded realistic PII (emails, API/Bearer/JWT/hex tokens, order IDs, ticket IDs,
  card numbers, phone numbers) and 2 leakage columns (assigned_agent, resolution_time_hrs).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

CHANNELS: Tuple[str, ...] = ("email", "chat", "web", "mobile")
PLAN_TIERS: Tuple[str, ...] = ("free", "pro", "enterprise")

CORE_TEAM_WEIGHTS: List[Tuple[str, float]] = [
    ("billing", 0.24),
    ("auth", 0.20),
    ("bugs", 0.24),
    ("shipping", 0.16),
    ("account", 0.16),
]
RARE_TEAM = "legal"
RARE_TEAM_COUNT = 6

AGENTS_BY_TEAM: Dict[str, Tuple[str, ...]] = {
    "billing": ("maya.patel", "david.kim"),
    "auth": ("elena.rodriguez", "omar.hassan"),
    "bugs": ("noah.chen", "priya.nair"),
    "shipping": ("lucas.meyer", "hannah.brooks"),
    "account": ("sofia.rossi", "liam.oconnor"),
    "legal": ("counsel.desk",),
}

FIRST_NAMES: Tuple[str, ...] = (
    "alex", "jordan", "taylor", "morgan", "casey", "sam", "riley",
    "jamie", "devon", "avery", "ravi", "meera", "nina", "chris",
)
DOMAINS: Tuple[str, ...] = (
    "acme.io", "northwind.com", "globex.co", "example.org", "mail.test", "contoso.net",
)

TEAM_TEMPLATES: Dict[str, Dict[str, Sequence[str]]] = {
    "billing": {
        "low": [
            "Question about annual invoice format",
            "Where can I download last quarter's receipt?",
            "Updating VAT number on future invoices",
            "Clarification on pro plan seat pricing",
        ],
        "medium": [
            "Promo code did not apply at checkout",
            "Need invoice copy for order {order_id}",
            "Card update failed during subscription renewal",
            "Refund status check for {order_id}",
        ],
        "high": [
            "Charged twice on my credit card for {order_id}",
            "Duplicate subscription charge this month",
            "Payment failed and account shows past due",
            "Unexpected overage charge on enterprise invoice",
        ],
        "urgent": [
            "Double charged thousands of dollars - urgent refund",
            "Production account suspended despite paid invoice {order_id}",
            "Unauthorized credit card charge detected immediately",
            "Checkout billing outage blocking all customer payments",
        ],
        "bodies": [
            "Hi team, I see two pending charges for {amount} on card {card}. Please check {order_id} and reply to {email}.",
            "Our finance department needs an updated receipt for {order_id}. Reference ticket {ticket_id} if helpful. Call me at {phone}.",
            "Checkout rejected my payment twice while renewing {plan} plan. The invoice link sent to {email} still shows unpaid.",
            "Please refund the duplicate fee from {order_id}. We already paid via ACH and I can share the confirmation on {phone}.",
            "I switched plans mid-cycle and the proration looks wrong. Can you review billing history for {email} and {ticket_id}?",
        ],
    },
    "auth": {
        "low": [
            "How to enable two-factor authentication",
            "Question about SSO configuration options",
            "Password complexity requirements documentation",
            "Setting up session timeout preferences",
        ],
        "medium": [
            "Password reset email not arriving",
            "2FA authenticator code keeps saying invalid",
            "Cannot reconnect Google OAuth login",
            "MFA recovery code not working on mobile",
        ],
        "high": [
            "Locked out of my account after password reset",
            "SSO login failing with SAML assertion error",
            "API token returning 401 unauthorized unexpectedly",
            "Team members randomly logged out every few minutes",
        ],
        "urgent": [
            "Security breach suspected - revoke API token now",
            "Entire organization locked out of SSO login outage",
            "Account hijacked and password changed without consent",
            "Critical authentication failure blocking production access",
        ],
        "bodies": [
            "When I send requests with {token} I immediately get HTTP 401. This started right after rotating credentials for {email}.",
            "I am completely locked out of my {plan} account after three 2FA retries. Please verify my identity via {phone}.",
            "Our Okta SSO integration stopped redirecting users. Error mentions invalid audience claim for {ticket_id}.",
            "I accidentally pasted {token} into a public issue. Please revoke it immediately and confirm at {email}.",
            "Reset emails sent to {email} never arrive even in spam. I tried from both web and mobile apps.",
        ],
    },
    "bugs": {
        "low": [
            "Minor typo on the settings page",
            "UI alignment glitch in dark mode footer",
            "Feature question: keyboard shortcut for search",
            "Tooltip flickers slightly on Firefox",
        ],
        "medium": [
            "CSV export drops accented characters",
            "Dashboard filter resets when refreshing page",
            "Search pagination skips page 2 intermittently",
            "Webhook retry payload has stale timestamp",
        ],
        "high": [
            "App crashes on export to PDF for large reports",
            "Data sync stuck at 80 percent since morning",
            "Mobile app freezes when uploading attachments",
            "500 internal server error on analytics endpoint",
        ],
        "urgent": [
            "Complete production outage - API returning 503",
            "Data loss after bulk edit on dashboard",
            "Service down for all users in our workspace",
            "Critical crash loop preventing any order processing",
        ],
        "bodies": [
            "Every time I click Export CSV on {ticket_id}, the tab crashes with an unhandled TypeError. Console logs mention token {token}.",
            "The mobile app throws a 500 error whenever I attach a screenshot. Repro account is {email}.",
            "Since the latest deploy our production workflow is broken. Related order {order_id} fails to update status.",
            "We noticed duplicate records after running the sync job overnight. Reach out to our on-call engineer at {phone}.",
            "Minor visual bug: the dropdown overlaps the Save button at 1280px width on Chrome. Not blocking, just annoying.",
        ],
    },
    "shipping": {
        "low": [
            "Question about international shipping regions",
            "How long does standard ground delivery take?",
            "Do you support PO box delivery addresses?",
            "Requesting carrier options for bulk orders",
        ],
        "medium": [
            "Tracking number has not updated in 3 days",
            "Need to change delivery address for {order_id}",
            "Package arrived missing packing slip",
            "Split shipment ETA inquiry for {order_id}",
        ],
        "high": [
            "Order {order_id} delivered to wrong address",
            "Shipment damaged in transit with broken items",
            "Express overnight delivery delayed past SLA",
            "Missing item from fulfilled package {order_id}",
        ],
        "urgent": [
            "Critical event shipment lost before deadline",
            "Urgent customs hold blocking paid express order {order_id}",
            "Wrong high-value pallet shipped to wrong city",
            "Lost package {order_id} - need immediate replacement dispatch",
        ],
        "bodies": [
            "My order {order_id} has been stuck in 'Label Created' since Monday. Can you check with the carrier and email {email}?",
            "The courier left package {order_id} at the wrong building. Please call me at {phone} to arrange redelivery.",
            "Two units were missing from the box when it arrived today. Packing ticket references {ticket_id}.",
            "The outer carton was crushed and items inside are unusable. I need a replacement shipped urgently for {order_id}.",
            "Before dispatch, please update the recipient email to {email} and confirm the express tracking link.",
        ],
    },
    "account": {
        "low": [
            "How to change workspace display name",
            "Question about transferring project ownership",
            "Can we add a secondary notification email?",
            "How to export profile data before cleanup",
        ],
        "medium": [
            "Unable to invite new teammate to workspace",
            "Update primary email address on my profile",
            "Role permission changes not saving properly",
            "Merge two duplicate user profiles for {email}",
        ],
        "high": [
            "Cannot delete inactive workspace members",
            "Admin privileges unexpectedly revoked for owner",
            "Account downgraded to free tier by mistake",
            "Cancel enterprise plan and confirm data retention",
        ],
        "urgent": [
            "Account erroneously terminated - restore access now",
            "Former employee still has admin access - remove immediately",
            "Urgent GDPR deletion request overdue for {email}",
            "Workspace ownership hijacked after transfer error",
        ],
        "bodies": [
            "Please update the primary account email from {email} to our new shared inbox and keep {ticket_id} linked.",
            "I tried inviting a colleague under our {plan} plan but the invite button stays disabled.",
            "A former contractor still appears as workspace admin. Please remove access right away and confirm via {phone}.",
            "After our plan change, all team roles reset to viewer. We need owner permissions restored for {email}.",
            "Please close the duplicate account associated with {email} and retain our main profile history.",
        ],
    },
}

LEGAL_TEMPLATES: List[Tuple[str, str, str]] = [
    ("Subpoena and records preservation notice", "Legal counsel requires preservation of logs linked to {order_id} and {ticket_id}. Contact {email}.", "urgent"),
    ("Request for signed DPA and GDPR addendum", "Our compliance officer requested an executed DPA before renewal. Please send to {email}.", "medium"),
    ("Trademark infringement formal complaint", "Please escalate this formal trademark notice regarding account {email} to your legal desk.", "high"),
    ("MSA redlines for enterprise procurement", "Attached redlines on liability cap and indemnification clauses. Reach counsel at {phone}.", "medium"),
    ("Regulatory audit inquiry on data residency", "Our regulator requested written confirmation of EU storage boundaries for {ticket_id}.", "high"),
    ("SOC 2 bridge letter and legal sign-off", "Please share the latest compliance attestation with {email} for vendor onboarding.", "low"),
]

AMBIGUOUS_SAMPLES: List[Tuple[str, str, str, str]] = [
    ("Weird thing happened", "Something looked off when I opened the app today. Not sure what happened, please check {ticket_id}.", "bugs", "low"),
    ("Need help please", "Hi, I ran into an issue earlier and could not finish what I was doing. Email me at {email}.", "account", "medium"),
    ("Quick question", "Is this the right place to ask about my recent order {order_id}? Thanks!", "shipping", "low"),
    ("It's not working", "Tried twice on mobile and desktop and it keeps failing. Can someone call {phone}?", "auth", "high"),
    ("Follow up on previous message", "Still waiting on an update for {ticket_id}. Nothing changed since yesterday.", "billing", "medium"),
    ("Urgent issue", "Please look into my account right away, things look wrong after the update. Reference {order_id}.", "billing", "urgent"),
]


def _make_pii(rng: random.Random) -> Dict[str, str]:
    name = rng.choice(FIRST_NAMES)
    domain = rng.choice(DOMAINS)
    email = f"{name}.{rng.randint(10, 999)}@{domain}"
    order_id = (
        f"ORD-{rng.randint(100000, 999999)}"
        if rng.random() < 0.7
        else f"#{rng.randint(100000, 999999)}"
    )
    ticket_ref = (
        f"T-{rng.randint(100, 9999)}"
        if rng.random() < 0.55
        else f"TICKET-{rng.randint(1000, 99999)}"
    )
    token_kind = rng.choice(("sk_fake", "bearer", "jwt", "hex"))
    if token_kind == "sk_fake":
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        token = "sk_fake_" + "".join(rng.choice(alphabet) for _ in range(24))
    elif token_kind == "bearer":
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        token = "Bearer " + "".join(rng.choice(alphabet) for _ in range(28))
    elif token_kind == "jwt":
        token = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
    else:
        token = "".join(rng.choice("0123456789abcdef") for _ in range(32))

    card = f"4242-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
    phone = rng.choice(
        (
            f"+1-{rng.randint(200, 999)}-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
            f"({rng.randint(200, 999)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
            f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}",
        )
    )
    amount = f"${rng.randint(19, 2499)}.{rng.choice(('00', '99', '50'))}"
    return {
        "email": email,
        "order_id": order_id,
        "ticket_id": ticket_ref,
        "token": token,
        "card": card,
        "phone": phone,
        "amount": amount,
    }


def _sample_priority(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return "low"
    if r < 0.60:
        return "medium"
    if r < 0.85:
        return "high"
    return "urgent"


def _sample_resolution_hrs(rng: random.Random, priority: str) -> float:
    base_map = {"urgent": 1.2, "high": 4.5, "medium": 14.0, "low": 32.0}
    base = base_map[priority]
    return round(max(0.1, rng.gauss(base, base * 0.35)), 2)


def generate_rows(total_rows: int = 1200, seed: int = 42) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    teams = [t for t, _ in CORE_TEAM_WEIGHTS]
    weights = [w for _, w in CORE_TEAM_WEIGHTS]

    rows: List[Dict[str, object]] = []
    rare_count = min(RARE_TEAM_COUNT, max(0, total_rows // 20))
    core_count = total_rows - rare_count
    ambiguous_count = max(1, int(core_count * 0.08))
    standard_count = core_count - ambiguous_count

    for idx in range(standard_count):
        team = rng.choices(teams, weights=weights, k=1)[0]
        priority = _sample_priority(rng)
        channel = rng.choices(CHANNELS, weights=(0.42, 0.24, 0.22, 0.12), k=1)[0]
        plan_tier = rng.choices(PLAN_TIERS, weights=(0.38, 0.40, 0.22), k=1)[0]

        pii = _make_pii(rng)
        tmpl = TEAM_TEMPLATES[team]
        subject = rng.choice(tmpl[priority]).format(plan=plan_tier, **pii)
        body = rng.choice(tmpl["bodies"]).format(plan=plan_tier, **pii)

        true_team = team
        true_priority = priority
        noise_roll = rng.random()
        if noise_roll < 0.035:
            true_team = rng.choice([t for t in teams if t != team])
        elif noise_roll < 0.075:
            order = ("low", "medium", "high", "urgent")
            p_i = order.index(priority)
            true_priority = order[max(0, min(len(order) - 1, p_i + rng.choice((-1, 1))))]

        rows.append(
            {
                "ticket_id": f"T-{1000 + idx}",
                "subject": subject,
                "body": body,
                "channel": channel,
                "plan_tier": plan_tier,
                "team": true_team,
                "priority": true_priority,
                "assigned_agent": rng.choice(AGENTS_BY_TEAM[true_team]),
                "resolution_time_hrs": _sample_resolution_hrs(rng, true_priority),
            }
        )

    for j in range(ambiguous_count):
        subj_t, body_t, amb_team, amb_prio = rng.choice(AMBIGUOUS_SAMPLES)
        pii = _make_pii(rng)
        channel = rng.choice(CHANNELS)
        plan_tier = rng.choice(PLAN_TIERS)
        if rng.random() < 0.45:
            amb_team = rng.choice(teams)
        if rng.random() < 0.45:
            amb_prio = _sample_priority(rng)

        rows.append(
            {
                "ticket_id": f"T-{1000 + standard_count + j}",
                "subject": subj_t.format(plan=plan_tier, **pii),
                "body": body_t.format(plan=plan_tier, **pii),
                "channel": channel,
                "plan_tier": plan_tier,
                "team": amb_team,
                "priority": amb_prio,
                "assigned_agent": rng.choice(AGENTS_BY_TEAM[amb_team]),
                "resolution_time_hrs": _sample_resolution_hrs(rng, amb_prio),
            }
        )

    for k in range(rare_count):
        subj_t, body_t, prio = LEGAL_TEMPLATES[k % len(LEGAL_TEMPLATES)]
        pii = _make_pii(rng)
        rows.append(
            {
                "ticket_id": f"T-{1000 + core_count + k}",
                "subject": subj_t.format(**pii),
                "body": body_t.format(**pii),
                "channel": "email",
                "plan_tier": "enterprise",
                "team": RARE_TEAM,
                "priority": prio,
                "assigned_agent": rng.choice(AGENTS_BY_TEAM[RARE_TEAM]),
                "resolution_time_hrs": _sample_resolution_hrs(rng, prio),
            }
        )

    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic support ticket CSV with PII, noise, and leakage columns."
    )
    parser.add_argument("--out", type=Path, default=Path("data/tickets.csv"))
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = generate_rows(total_rows=args.rows, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ticket_id", "subject", "body", "channel", "plan_tier",
        "team", "priority", "assigned_agent", "resolution_time_hrs",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    team_counts: Dict[str, int] = {}
    prio_counts: Dict[str, int] = {}
    for row in rows:
        team_counts[str(row["team"])] = team_counts.get(str(row["team"]), 0) + 1
        prio_counts[str(row["priority"])] = prio_counts.get(str(row["priority"]), 0) + 1

    print(f"Wrote {len(rows)} rows to {args.out}")
    print(f"Team distribution: {dict(sorted(team_counts.items()))}")
    print(f"Priority distribution: {dict(sorted(prio_counts.items()))}")


if __name__ == "__main__":
    main()
