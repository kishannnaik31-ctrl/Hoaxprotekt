"""Hand-written synthetic sanity-check messages for prediction smoke tests.

These messages are NOT dataset records and NOT training data.  They exist only
to exercise the prediction path (including empty/punctuation edge cases) and to
make the reported probabilities inspectable.  A prediction on these examples
is not evidence of real-world model accuracy.
"""
from __future__ import annotations

from typing import Any

SYNTHETIC_SANITY_NOTE = (
    "Hand-written synthetic sanity-check examples; not dataset records, not used "
    "for training, and not evidence of real-world accuracy."
)

SANITY_EXAMPLES: tuple[dict[str, str], ...] = (
    {
        "name": "legit_internship",
        "category": "legitimate internship",
        "text": (
            "Dear final-year students, our university placement cell is sharing an "
            "approved summer internship at Acme Analytics. Applications close on 15 "
            "January. No fee is charged at any stage; apply through the official "
            "placement portal."
        ),
    },
    {
        "name": "fake_internship_fee",
        "category": "fake internship registration-fee message",
        "text": (
            "URGENT internship confirmed! Pay Rs. 2500 registration fee today to lock "
            "your seat. Limited slots, send payment screenshot on WhatsApp immediately."
        ),
    },
    {
        "name": "placement_guarantee",
        "category": "suspicious placement guarantee message",
        "text": (
            "100% placement guarantee! Get a job in top MNC with salary 80000 per "
            "month. Only 5 seats left, pay processing charge now."
        ),
    },
    {
        "name": "fake_certification",
        "category": "fake certification message",
        "text": (
            "Get an ISO certified data science certificate in 2 hours without any "
            "exam. Pay $49 and receive your certificate instantly on WhatsApp. Valid "
            "for all job applications."
        ),
    },
    {
        "name": "legit_course_ad",
        "category": "legitimate course advertisement",
        "text": (
            "Our college computer science department announces a free six-week Python "
            "workshop starting 5 February. Register with your student ID on the "
            "department website; no payment is required."
        ),
    },
    {
        "name": "phishing_credentials",
        "category": "phishing-style credential request",
        "text": (
            "Your student email account will be suspended. Click "
            "http://student-portal-verify.example and enter your username, password "
            "and OTP to confirm your internship application."
        ),
    },
    {
        "name": "empty_message",
        "category": "empty message",
        "text": "",
    },
    {
        "name": "punctuation_only",
        "category": "punctuation-only message",
        "text": "!!! ... ??? ---",
    },
    {
        "name": "unseen_legit_offer",
        "category": "unseen legitimate offer letter",
        "text": (
            "Congratulations! You have been selected for a paid research "
            "assistantship at the university lab. The offer letter is available in "
            "your student portal. Please contact the department office if you have "
            "questions."
        ),
    },
    {
        "name": "unseen_ambiguous_offer",
        "category": "unseen ambiguous work-from-home offer",
        "text": (
            "Earn while you learn! Work from home internship, daily payout, no "
            "interview, register with a small security deposit."
        ),
    },
)


def get_sanity_examples() -> list[dict[str, str]]:
    """Return copies of the synthetic sanity-check examples."""
    return [dict(example) for example in SANITY_EXAMPLES]


def run_sanity_predictions(bundle: Any) -> list[dict[str, Any]]:
    """Run the local prediction path on the synthetic sanity examples.

    Returns a list of dicts with ``name``, ``category``, ``probability``,
    ``threshold`` and ``label``.  Text is not echoed in the result.
    """
    from .bundle import predict_text, validate_bundle

    normalized = validate_bundle(bundle)
    results: list[dict[str, Any]] = []
    for example in SANITY_EXAMPLES:
        probability, label = predict_text(example["text"], normalized)
        results.append(
            {
                "name": example["name"],
                "category": example["category"],
                "probability": probability,
                "threshold": normalized["threshold"],
                "label": label,
            }
        )
    return results
