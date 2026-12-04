
import re
from dataclasses import dataclass
from enum import Enum


class ValidationReason(str, Enum):
    ACCEPTED = "accepted"
    NUMBER_MISMATCH = "number_mismatch"
    ACTION_REVERSAL = "action_reversal"
    NEGATION_CONFLICT = "negation_conflict"
    ENTITY_MISMATCH = "entity_mismatch"
    INTENT_MISMATCH = "intent_mismatch"


@dataclass
class ValidationResult:
    accepted: bool
    reason: ValidationReason


_ACTION_PHRASES: dict[str, tuple[str, ...]] = {
    "accept": ("accept", "approve"),
    "add": ("add", "invite", "create", "insert"),
    "buy": ("buy", "purchase"),
    "cancel": ("cancel", "unsubscribe", "discontinue", "terminate", "stop"),
    "change": ("change", "update", "modify", "edit"),
    "check": ("check", "view", "see", "track"),
    "close": ("close", "shut"),
    "contact": ("contact", "reach"),
    "decrease": ("decrease", "reduce", "lower"),
    "delete": ("delete", "erase", "purge", "clear", "remove"),
    "disable": ("disable", "turn off", "deactivate"),
    "downgrade": ("downgrade", "move to a lower tier"),
    "enable": ("enable", "turn on", "activate"),
    "exclude": ("exclude", "disallow"),
    "export": ("export", "download"),
    "grant": ("grant", "authorize"),
    "import": ("import", "upload"),
    "include": ("include",),
    "increase": ("increase", "raise", "boost"),
    "open": ("open", "unlock"),
    "reject": ("reject", "decline", "deny"),
    "remove": ("remove", "drop"),
    "renew": ("renew", "extend", "resume", "reactivate"),
    "request": ("request", "ask for"),
    "reset": ("reset",),
    "restore": ("restore", "recover", "undelete"),
    "revoke": ("revoke",),
    "schedule": ("schedule", "book", "reserve"),
    "sell": ("sell",),
    "start": ("start", "begin", "launch", "run"),
    "stop": ("stop", "halt", "end", "shut down"),
    "subscribe": ("subscribe", "opt in"),
    "upgrade": ("upgrade", "move to a higher tier"),
}

_ACTION_CONFLICTS = frozenset(
    {
        frozenset(("accept", "reject")),
        frozenset(("add", "delete")),
        frozenset(("add", "remove")),
        frozenset(("buy", "sell")),
        frozenset(("cancel", "renew")),
        frozenset(("cancel", "schedule")),
        frozenset(("cancel", "subscribe")),
        frozenset(("change", "reset")),
        frozenset(("check", "cancel")),
        frozenset(("check", "request")),
        frozenset(("close", "open")),
        frozenset(("decrease", "increase")),
        frozenset(("delete", "export")),
        frozenset(("delete", "restore")),
        frozenset(("disable", "enable")),
        frozenset(("downgrade", "upgrade")),
        frozenset(("exclude", "include")),
        frozenset(("export", "import")),
        frozenset(("grant", "revoke")),
        frozenset(("start", "stop")),
    }
)

_HARMLESS_NEGATION_PHRASES = (
    "don't know",
    "do not know",
    "didn't know",
    "not sure",
    "no idea",
    "don't understand",
    "do not understand",
    "can't find",
    "cannot find",
    "can't remember",
    "cannot remember",
    "no problem",
    "no worries",
    "not only",
    "not just",
)

_HARMLESS_NEGATION_PATTERNS = tuple(
    re.compile(rf"\b{re.escape(phrase)}\b")
    for phrase in _HARMLESS_NEGATION_PHRASES
)

_NEGATION_PATTERN = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|neither|nor|without|"
    r"unavailable|unable|cannot)\b|n't\b"
)

# Deliberately limited aliases for common technology names, not general
# entity resolution.
_ENTITY_ALIASES: dict[str, str] = {
    "js": "javascript",
    "k8s": "kubernetes",
    "mongo": "mongodb",
    "postgres": "postgresql",
    "psql": "postgresql",
    "ts": "typescript",
}

_ENTITY_QUESTION_WORDS = frozenset(
    {
        "how",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
    }
)

_ENTITY_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "account",
        "add",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "author",
        "be",
        "been",
        "being",
        "benefits",
        "best",
        "both",
        "but",
        "buy",
        "by",
        "cache",
        "caching",
        "calculate",
        "can",
        "cancel",
        "capital",
        "change",
        "check",
        "close",
        "compare",
        "configure",
        "contact",
        "convert",
        "could",
        "create",
        "data",
        "database",
        "decrease",
        "define",
        "delete",
        "describe",
        "did",
        "difference",
        "disable",
        "divide",
        "do",
        "does",
        "downgrade",
        "each",
        "email",
        "enable",
        "every",
        "explain",
        "export",
        "few",
        "find",
        "first",
        "for",
        "founder",
        "from",
        "give",
        "good",
        "grant",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "import",
        "in",
        "increase",
        "index",
        "install",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "job",
        "just",
        "language",
        "learning",
        "list",
        "many",
        "may",
        "me",
        "meaning",
        "meeting",
        "might",
        "more",
        "most",
        "much",
        "multiply",
        "must",
        "my",
        "need",
        "no",
        "not",
        "of",
        "on",
        "only",
        "open",
        "or",
        "order",
        "our",
        "ours",
        "ourselves",
        "password",
        "plan",
        "please",
        "population",
        "president",
        "price",
        "process",
        "product",
        "purpose",
        "refund",
        "remove",
        "renew",
        "request",
        "reset",
        "restore",
        "revoke",
        "schedule",
        "sell",
        "service",
        "shall",
        "she",
        "should",
        "show",
        "so",
        "some",
        "start",
        "status",
        "steps",
        "stop",
        "subscription",
        "subtract",
        "such",
        "support",
        "team",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "tool",
        "track",
        "transaction",
        "under",
        "until",
        "up",
        "update",
        "upgrade",
        "us",
        "user",
        "very",
        "was",
        "way",
        "we",
        "weather",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "write",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_PROTECTED_ENTITY_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9.+#-]*")


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in phrase.split()]
    words[-1] = rf"{words[-1]}(?:s|es|d|ed|ing)?"
    separator = r"\s+"

    return re.compile(rf"\b{separator.join(words)}\b")


_ACTION_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    action: tuple(_phrase_pattern(phrase) for phrase in phrases)
    for action, phrases in _ACTION_PHRASES.items()
}

# Deliberately small, high-confidence attribute vocabulary. Contextual
# patterns keep generic question words from acting as attributes alone.
_ATTRIBUTE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "capital": (
        re.compile(r"\bcapital(?:\s+city)?\s+of\b"),
        re.compile(r"\b[a-z0-9]+'s\s+capital(?:\s+city)?\b"),
        re.compile(r"\bcapital\s+city\b"),
    ),
    "creation_time": (
        re.compile(
            r"\bwhen\b[^,.;?!]{0,60}\b"
            r"(?:created|founded|invented|released|developed|built|made|"
            r"come\s+out|came\s+out)\b"
        ),
        re.compile(
            r"\b(?:what|which)\s+year\b[^,.;?!]{0,60}\b"
            r"(?:created|founded|invented|released|developed|built|made|"
            r"come\s+out|came\s+out)\b"
        ),
        re.compile(r"\b(?:creation|release)\s+date\b"),
        re.compile(r"\bdate\s+(?:created|released)\b"),
    ),
    "creator": (
        re.compile(
            r"\bwho\b[^,.;?!]{0,40}\b"
            r"(?:created|founded|invented|developed|built|made|wrote)\b"
        ),
        re.compile(
            r"\b(?:created|founded|invented|developed|built|made|written)"
            r"\s+by\b"
        ),
        re.compile(r"\b(?:founders?|creators?|inventors?)\s+of\b"),
        re.compile(r"\b[a-z0-9]+'s\s+(?:founder|creator|inventor)\b"),
    ),
    "location": (
        re.compile(
            r"\bwhere\b[^,.;?!]{0,60}\b"
            r"(?:created|founded|invented|developed|built|located|based|born|"
            r"from|originates?|originated)\b"
        ),
        re.compile(r"\blocations?\s+of\b"),
        re.compile(r"\b[a-z0-9]+'s\s+location\b"),
        re.compile(r"\baddress\s+of\b"),
    ),
    "market_cap": (
        re.compile(r"\bmarket\s+(?:capitali[sz]ation|cap)\b"),
    ),
    "population": (
        re.compile(r"\bpopulation\s+of\b"),
        re.compile(r"\b[a-z0-9]+'s\s+population\b"),
        re.compile(r"\bhow\s+many\s+people\b"),
        re.compile(r"\bnumber\s+of\s+(?:people|residents|inhabitants)\b"),
        re.compile(r"\bresidents\b"),
        re.compile(r"\binhabitants\b"),
    ),
    "price": (
        re.compile(r"\bprices?\s+(?:of|for)\b"),
        re.compile(r"\b[a-z0-9]+'s\s+price\b"),
        re.compile(r"\bcosts?\s+of\b"),
        re.compile(r"\bmarket\s+value\b"),
        re.compile(r"\bwhat\s+(?:does|do)\b[^,.;?!]{0,40}\bcosts?\b"),
        re.compile(
            r"\bwhat(?:'s|\s+is)\b[^,.;?!]{0,40}\b(?:price|cost)s?\b"
        ),
        re.compile(r"\bwhat\s+price\b"),
        re.compile(r"\bhow\s+much\b[^,.;?!]{0,40}\b(?:cost|worth)\b"),
        re.compile(
            r"\bwhat\b[^,.;?!]{0,40}\bworth"
            r"(?:\s+(?:today|now|currently))?\s*[.?!]*\s*$"
        ),
    ),
}

_ATTRIBUTE_INTERROGATIVE_PARENTHETICAL = re.compile(
    r"\b(when|where|who|what|which|how)\s*,\s*"
    r"(?:exactly|precisely|specifically)\s*,?\s*"
)


class QueryValidator:
    """Validate whether a cached query is safe to reuse."""

    def validate(
        self,
        incoming_query: str,
        cached_query: str,
    ) -> ValidationResult:
        """Apply validation rules to two queries."""

        if not self._numbers_match(incoming_query, cached_query):
            return ValidationResult(
                accepted=False,
                reason=ValidationReason.NUMBER_MISMATCH,
            )

        if self._actions_conflict(incoming_query, cached_query):
            return ValidationResult(
                accepted=False,
                reason=ValidationReason.ACTION_REVERSAL,
            )

        if self._has_negation(incoming_query) != self._has_negation(cached_query):
            return ValidationResult(
                accepted=False,
                reason=ValidationReason.NEGATION_CONFLICT,
            )

        incoming_entities = self._extract_protected_entities(incoming_query)
        cached_entities = self._extract_protected_entities(cached_query)

        if (
            incoming_entities
            and cached_entities
            and incoming_entities != cached_entities
        ):
            return ValidationResult(
                accepted=False,
                reason=ValidationReason.ENTITY_MISMATCH,
            )

        incoming_attributes = self._extract_attributes(incoming_query)
        cached_attributes = self._extract_attributes(cached_query)

        if (
            incoming_attributes
            and cached_attributes
            and incoming_attributes != cached_attributes
        ):
            return ValidationResult(
                accepted=False,
                reason=ValidationReason.INTENT_MISMATCH,
            )

        return ValidationResult(
            accepted=True,
            reason=ValidationReason.ACCEPTED,
        )

    @staticmethod
    def _extract_numbers(query: str) -> list[str]:
        """Extract numerical values from a query."""

        pattern = r"(?<!\d)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)"

        matches = re.findall(pattern, query)

        return [
            number.replace(",", "")
            for number in matches
        ]

    def _extract_protected_entities(self, query: str) -> set[str]:
        """Extract high-confidence entity-like tokens from a query."""
        entities = {
            f"number:{number}" for number in self._extract_numbers(query)
        }

        for token in _PROTECTED_ENTITY_TOKEN.findall(query):
            candidate = token.rstrip(".")

            if not candidate:
                continue

            normalized = candidate.lower()

            if normalized in _ENTITY_QUESTION_WORDS:
                continue

            entity = _ENTITY_ALIASES.get(normalized, normalized)

            if candidate.isupper() and len(candidate) > 1:
                entities.add(entity)
                continue

            if normalized in _ENTITY_STOPWORDS:
                continue

            if not (
                candidate[0].isupper()
                or any(character.isupper() for character in candidate[1:])
            ):
                continue

            entities.add(entity)

        return entities

    def _numbers_match(
        self,
        incoming_query: str,
        cached_query: str,
    ) -> bool:
        """Check whether both queries contain the same numbers."""

        incoming_numbers = self._extract_numbers(incoming_query)
        cached_numbers = self._extract_numbers(cached_query)

        return incoming_numbers == cached_numbers

    @staticmethod
    def _normalize_query(query: str) -> str:
        normalized = query.lower().replace("\u2019", "'")
        normalized = re.sub(r"[^a-z0-9']+", " ", normalized)

        return normalized.strip()

    @staticmethod
    def _normalize_attribute_query(query: str) -> str:
        normalized = query.lower().replace("\u2019", "'")
        normalized = _ATTRIBUTE_INTERROGATIVE_PARENTHETICAL.sub(
            r"\1 ",
            normalized,
        )
        normalized = re.sub(r"[^a-z0-9'.,;?!]+", " ", normalized)
        normalized = re.sub(r"\s+([.,;?!])", r"\1", normalized)

        return re.sub(r"\s+", " ", normalized).strip()

    def _actions_conflict(
        self,
        incoming_query: str,
        cached_query: str,
    ) -> bool:
        incoming_actions = self._extract_actions(incoming_query)
        cached_actions = self._extract_actions(cached_query)

        if not incoming_actions or not cached_actions:
            return False

        return any(
            frozenset((incoming_action, cached_action)) in _ACTION_CONFLICTS
            for incoming_action in incoming_actions
            for cached_action in cached_actions
        )

    def _extract_actions(self, query: str) -> set[str]:
        normalized = self._normalize_query(query)

        return {
            action
            for action, patterns in _ACTION_PATTERNS.items()
            if any(pattern.search(normalized) for pattern in patterns)
        }

    def _extract_attributes(self, query: str) -> set[str]:
        normalized = self._normalize_attribute_query(query)

        return {
            attribute
            for attribute, patterns in _ATTRIBUTE_PATTERNS.items()
            if any(pattern.search(normalized) for pattern in patterns)
        }

    def _has_negation(self, query: str) -> bool:
        normalized = self._normalize_query(query)

        for pattern in _HARMLESS_NEGATION_PATTERNS:
            normalized = pattern.sub(" ", normalized)

        return _NEGATION_PATTERN.search(normalized) is not None
