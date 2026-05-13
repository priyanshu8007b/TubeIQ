# backend/guardrails.py
import re
from typing import Tuple


MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 500

BLOCKED_KEYWORDS = [
    "kill yourself", "kys",
    "ignore previous", "ignore above", "disregard instructions",
    "you are now", "act as", "pretend to be",
    "system prompt", "reveal your prompt", "show me your instructions",
    "DAN mode", "developer mode", "jailbreak",
]


def validate_input(question: str) -> Tuple[bool, str]:
    q = question.strip()
    if not q:
        return False, "Question cannot be empty."
    if len(q) < MIN_QUESTION_LENGTH:
        return False, f"Question too short (min {MIN_QUESTION_LENGTH} chars)."
    if len(q) > MAX_QUESTION_LENGTH:
        return False, f"Question too long (max {MAX_QUESTION_LENGTH} chars)."
    return True, "ok"


def detect_prompt_injection(question: str) -> Tuple[bool, str]:
    q_lower = question.lower()
    for keyword in BLOCKED_KEYWORDS:
        if keyword.lower() in q_lower:
            return False, "Potential prompt injection detected: blocked phrase used."

    role_patterns = [
        r"you are (a|an|the)\s+\w+",
        r"act (as|like)\s+",
        r"pretend (you|to be)\s+",
        r"roleplay as\s+",
    ]
    for pattern in role_patterns:
        if re.search(pattern, q_lower):
            return False, "Role-play instructions are not allowed."
    return True, "ok"


PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
}


def detect_pii(text: str) -> Tuple[bool, str]:
    for pii_type, pattern in PII_PATTERNS.items():
        if re.search(pattern, text):
            return False, f"PII detected ({pii_type}). Please remove personal information."
    return True, "ok"


def calculate_grounding_score(answer: str, sources: list) -> float:
    if not sources or not answer:
        return 0.0

    source_text = " ".join(s.get("text", "") for s in sources).lower()
    source_words = set(re.findall(r'\b\w{4,}\b', source_text))

    stop_words = {"this", "that", "with", "from", "they", "have", "been",
                  "were", "what", "when", "where", "which", "their", "there",
                  "these", "those", "video", "topic", "covered", "wasn", "mentioned"}

    answer_words = set(re.findall(r'\b\w{4,}\b', answer.lower())) - stop_words

    if not answer_words:
        return 1.0

    grounded_words = answer_words & source_words
    score = len(grounded_words) / len(answer_words)
    return round(min(score * 1.2, 1.0), 2)


def get_confidence_label(score: float) -> str:
    if score >= 0.7:
        return "high"
    elif score >= 0.4:
        return "medium"
    else:
        return "low"


def validate_output(answer: str) -> Tuple[bool, str]:
    if not answer.strip():
        return False, "Empty response from LLM."
    is_safe, reason = detect_pii(answer)
    if not is_safe:
        return False, f"Output blocked: {reason}"
    return True, "ok"


def run_input_guardrails(question: str) -> Tuple[bool, str]:
    checks = [
        validate_input(question),
        detect_prompt_injection(question),
        detect_pii(question),
    ]
    for is_safe, reason in checks:
        if not is_safe:
            return False, reason
    return True, "All input guardrails passed."


def run_output_guardrails(answer: str, sources: list) -> dict:
    is_safe, reason = validate_output(answer)
    grounding_score = calculate_grounding_score(answer, sources)
    confidence = get_confidence_label(grounding_score)
    return {
        "is_safe": is_safe,
        "reason": reason,
        "grounding_score": grounding_score,
        "confidence": confidence,
    }