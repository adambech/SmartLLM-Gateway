
import pytest

from smartllm_gateway.services.query_validator import (
    QueryValidator,
    ValidationReason,
)


@pytest.fixture
def validator():
    return QueryValidator()


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is the temperature at 20 degrees?",
            "Tell me the temperature at 20 degrees.",
        ),
        (
            "What is 10 multiplied by 10?",
            "Calculate 10 times 10.",
        ),
    ],
)
def test_matching_numbers_are_accepted(
    validator, incoming, cached
):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is the temperature at 30 degrees?",
            "What is the temperature at 20 degrees?",
        ),
        (
            "What is 10 multiplied by 20?",
            "What is 10 multiplied by 10?",
        ),
    ],
)
def test_different_numbers_are_rejected(
    validator, incoming, cached
):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.NUMBER_MISMATCH


def test_query_without_numbers_is_accepted(validator):
    result = validator.validate(
        "Explain semantic caching",
        "What is semantic caching?",
    )

    assert result.accepted is True


def test_number_order_matters(validator):
    result = validator.validate(
        "Subtract 10 from 20",
        "Subtract 20 from 10",
    )

    assert result.accepted is False


def test_repeated_numbers_matter(validator):
    result = validator.validate(
        "What is 10 multiplied by 10?",
        "What is 10 multiplied by 20?",
    )

    assert result.accepted is False


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "Is Python a compiled language?",
            "Is Python not a compiled language?",
        ),
        (
            "Does the service support refunds?",
            "Does the service not support refunds?",
        ),
        (
            "Is the product available in Europe?",
            "Is the product unavailable in Europe?",
        ),
        (
            "Can users export their data?",
            "Can users never export their data?",
        ),
        (
            "Should I enable backups?",
            "Should I not enable backups?",
        ),
    ],
)
def test_negation_conflicts_are_rejected(validator, incoming, cached):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.NEGATION_CONFLICT


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "I don't know how to reset my password.",
            "How do I reset my password?",
        ),
        (
            "I'm not sure how to cancel my subscription.",
            "How do I cancel my subscription?",
        ),
        (
            "I can't find the API documentation.",
            "Where can I find the API documentation?",
        ),
        (
            "No problem, please explain semantic caching.",
            "Please explain semantic caching.",
        ),
        (
            "I have no idea how to enable notifications.",
            "How do I enable notifications?",
        ),
        (
            "I don't understand this. Can you explain Docker?",
            "Can you explain Docker?",
        ),
    ],
)
def test_harmless_negation_is_accepted(validator, incoming, cached):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "How do I cancel my subscription?",
            "How do I renew my subscription?",
        ),
        (
            "How do I enable my account?",
            "How do I disable my account?",
        ),
        (
            "How do I increase the price by 10%?",
            "How do I decrease the price by 10%?",
        ),
        (
            "How do I delete my account?",
            "How do I restore my account?",
        ),
        (
            "How do I start the backup job?",
            "How do I stop the backup job?",
        ),
    ],
)
def test_action_reversals_are_rejected(validator, incoming, cached):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.ACTION_REVERSAL


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "How do I reset my password?",
            "How do I change my password?",
        ),
        (
            "How do I export my data?",
            "How do I delete my data?",
        ),
        (
            "How do I add a new user to my team?",
            "How do I remove a user from my team?",
        ),
        (
            "How do I check the status of my order?",
            "How do I cancel my order?",
        ),
        (
            "How do I request a refund?",
            "How do I check my refund status?",
        ),
    ],
)
def test_same_entity_different_actions_are_rejected(
    validator, incoming, cached
):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.ACTION_REVERSAL


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "How do I cancel my subscription?",
            "I want to stop my subscription.",
        ),
        (
            "How do I renew my subscription?",
            "I want to extend my subscription.",
        ),
        (
            "How do I delete my account?",
            "Please remove my account.",
        ),
        (
            "How do I enable two-factor authentication?",
            "I want to turn on two-factor authentication.",
        ),
        (
            "How do I disable notifications?",
            "I want to turn off notifications.",
        ),
        (
            "How do I schedule a meeting?",
            "How do I book a meeting?",
        ),
        (
            "How do I track my order?",
            "How do I check the status of my order?",
        ),
        (
            "How do I change my email address?",
            "How do I update my email address?",
        ),
    ],
)
def test_action_synonyms_are_accepted(validator, incoming, cached):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "How do I import my contacts?",
            "How do I export my contacts?",
        ),
        (
            "How do I export my contacts?",
            "How do I import my contacts?",
        ),
    ],
)
def test_shared_action_does_not_hide_action_conflict(
    validator,
    incoming,
    cached,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.ACTION_REVERSAL


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is the best way to reach customer support?",
            "How do I contact customer support?",
        ),
        (
            "How do I upload contacts?",
            "How do I import contacts?",
        ),
    ],
)
def test_shared_action_synonyms_remain_accepted(
    validator,
    incoming,
    cached,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is the capital of Morocco?",
            "What is the capital of Algeria?",
        ),
        (
            "What is the population of Osaka?",
            "What is the population of Tokyo?",
        ),
        (
            "Explain MySQL indexing.",
            "Explain PostgreSQL indexing.",
        ),
        (
            "How do I configure MongoDB?",
            "How do I configure Redis?",
        ),
        (
            "What is the weather in London?",
            "What is the weather in Paris?",
        ),
        (
            "Who founded Apple?",
            "Who founded Microsoft?",
        ),
    ],
)
def test_entity_mismatches_are_rejected(validator, incoming, cached):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.ENTITY_MISMATCH


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is Algeria's capital?",
            "What is the population of Algeria?",
        ),
        (
            "When was Python created?",
            "Who created Python?",
        ),
        (
            "What is the price of Bitcoin?",
            "What is Bitcoin's market capitalization?",
        ),
        (
            "When was Python created?",
            "Where was Python created?",
        ),
        (
            "What year was Python created?",
            "Who created Python?",
        ),
        (
            "When did Python come out?",
            "Who created Python?",
        ),
        (
            "How much is Bitcoin worth?",
            "What is Bitcoin's market capitalization?",
        ),
        (
            "What is Bitcoin's market value?",
            "What is the market capitalization of Bitcoin?",
        ),
        (
            "What does Bitcoin cost?",
            "What is Bitcoin's market capitalization?",
        ),
        (
            "What's the Bitcoin price?",
            "What is Bitcoin's market capitalization?",
        ),
        (
            "What price is Bitcoin?",
            "What is Bitcoin's market capitalization?",
        ),
        (
            "Where is Python from?",
            "Who created Python?",
        ),
        (
            "What is the capital of Algeria and how many people live there?",
            "What is the population of Algeria?",
        ),
    ],
)
def test_same_entity_different_attributes_are_rejected(
    validator,
    incoming,
    cached,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == ValidationReason.INTENT_MISMATCH


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is Algeria's capital?",
            "Which city is the capital of Algeria?",
        ),
        (
            "Who founded Python?",
            "Who created Python?",
        ),
        (
            "What is the population of Tokyo?",
            "How many people live in Tokyo?",
        ),
        (
            "What is the price of Bitcoin?",
            "What is the current price of Bitcoin?",
        ),
        (
            "When was Python created?",
            "When was Python released?",
        ),
        (
            "What is the capital city of Algeria?",
            "What is Algeria's capital?",
        ),
        (
            "Who is the creator of Python?",
            "Who created Python?",
        ),
        (
            "What is the cost of Bitcoin?",
            "How much does Bitcoin cost?",
        ),
        (
            "What is Bitcoin worth?",
            "What is the price of Bitcoin?",
        ),
        (
            "What does Bitcoin cost?",
            "How much does Bitcoin cost?",
        ),
        (
            "What's the Bitcoin price?",
            "What is the price of Bitcoin?",
        ),
        (
            "What price is Bitcoin?",
            "What is the price of Bitcoin?",
        ),
        (
            "What is Bitcoin's market value?",
            "What is the price of Bitcoin?",
        ),
        (
            "What is the market value of my house?",
            "What is the price of my house?",
        ),
        (
            "When did Python come out?",
            "When was Python released?",
        ),
        (
            "Where is Python from?",
            "Where was Python created?",
        ),
        (
            "What is Tokyo's population?",
            "What is the population of Tokyo?",
        ),
    ],
)
def test_attribute_preserving_paraphrases_are_accepted(
    validator,
    incoming,
    cached,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


def test_one_sided_attribute_does_not_cause_rejection(validator):
    result = validator.validate(
        "Explain Python.",
        "Who created Python?",
    )

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


@pytest.mark.parametrize("separator", [". ", ", ", "; ", "? ", "?   "])
@pytest.mark.parametrize(
    "first,second",
    [
        ("When is the meeting", "Python was created recently."),
        ("Who is the manager", "The company was founded recently."),
        ("Where is the office", "The company was founded recently."),
        ("What is the meeting", "The ticket cost is irrelevant."),
    ],
)
def test_cross_clause_attributes_are_not_extracted(
    validator,
    first,
    second,
    separator,
):
    query = f"{first}{separator}{second}"

    assert validator._extract_attributes(query) == set()


@pytest.mark.parametrize(
    "query,expected",
    [
        ("When was Python created?", {"creation_time"}),
        ("What is Bitcoin worth?", {"price"}),
        ("What is Bitcoin worth!", {"price"}),
        ("What is Bitcoin worth?   ", {"price"}),
        ("What is the price of Bitcoin?", {"price"}),
        ("Who founded Python?", {"creator"}),
        ("Where was Python created?", {"location"}),
        ("When, exactly, was Python created?", {"creation_time"}),
    ],
)
def test_same_clause_attribute_extraction_is_preserved(
    validator,
    query,
    expected,
):
    assert validator._extract_attributes(query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            (
                "The company was founded in 2010. "
                "What is its market capitalization?"
            ),
            {"market_cap"},
        ),
        (
            "The company was founded in 2010. Who founded it?",
            {"creator"},
        ),
        (
            "Python was created in 1991; when was it released?",
            {"creation_time"},
        ),
        (
            (
                "What is the capital of Algeria? "
                "The population is also important."
            ),
            {"capital"},
        ),
        (
            (
                "I think the price is reasonable, "
                "but what is the market capitalization?"
            ),
            {"market_cap"},
        ),
    ],
)
def test_investigation_examples_retain_expected_attributes(
    validator,
    query,
    expected,
):
    assert validator._extract_attributes(query) == expected


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "What is the capital of Algeria?",
            "How much capital do I need to start a business?",
        ),
        (
            "What is a creator economy?",
            "Who created Python?",
        ),
        (
            "When is the meeting?",
            "Where is the office?",
        ),
        (
            "What is worth noting about Python?",
            "When was Python created?",
        ),
        (
            "What is worth doing in Paris?",
            "When was Paris founded?",
        ),
    ],
)
def test_ambiguous_or_generic_terms_do_not_force_intent_rejection(
    validator,
    incoming,
    cached,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


@pytest.mark.parametrize(
    "incoming,cached,expected_reason",
    [
        (
            "What is the population of Algeria in 2020?",
            "What is the capital of Algeria in 2019?",
            ValidationReason.NUMBER_MISMATCH,
        ),
        (
            "How do I increase the price by 10%?",
            "How do I decrease the price by 10%?",
            ValidationReason.ACTION_REVERSAL,
        ),
        (
            "What is the population of Algeria?",
            "What is not the population of Algeria?",
            ValidationReason.NEGATION_CONFLICT,
        ),
        (
            "What is the capital of Morocco?",
            "What is the population of Algeria?",
            ValidationReason.ENTITY_MISMATCH,
        ),
    ],
)
def test_existing_validation_precedes_intent_validation(
    validator,
    incoming,
    cached,
    expected_reason,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is False
    assert result.reason == expected_reason


def test_version_mismatch_keeps_number_mismatch_reason(validator):
    result = validator.validate(
        "How do I install Python 3.13?",
        "How do I install Python 3.12?",
    )

    assert result.accepted is False
    assert result.reason == ValidationReason.NUMBER_MISMATCH


@pytest.mark.parametrize(
    "incoming,cached",
    [
        (
            "Which city is the capital of France?",
            "What is the capital of France?",
        ),
        (
            "Explain how the HTTP protocol works.",
            "How does HTTP work?",
        ),
        (
            "How do I set up Redis?",
            "How do I configure Redis?",
        ),
        (
            "What's the weather in Paris?",
            "What is the weather in Paris?",
        ),
        (
            "How do I install Python version 3.12?",
            "How do I install Python 3.12?",
        ),
        (
            "Who was the founder of Microsoft?",
            "Who founded Microsoft?",
        ),
        (
            "How do I configure MongoDB?",
            "How do I configure Mongo?",
        ),
        (
            "Is JavaScript supported?",
            "Is JS supported?",
        ),
    ],
)
def test_entity_preserving_paraphrases_are_accepted(
    validator,
    incoming,
    cached,
):
    result = validator.validate(incoming, cached)

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


def test_sentence_initial_entities_are_compared(validator):
    result = validator.validate(
        "Morocco is a country.",
        "Algeria is a country.",
    )

    assert result.accepted is False
    assert result.reason == ValidationReason.ENTITY_MISMATCH


def test_sentence_initial_entity_can_match(validator):
    result = validator.validate(
        "Algeria is a country.",
        "Which country is Algeria?",
    )

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


def test_sentence_initial_common_word_is_not_an_entity(validator):
    result = validator.validate(
        "Machine learning is useful.",
        "What is machine learning?",
    )

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


def test_acronym_changes_are_rejected(validator):
    result = validator.validate(
        "How does HTTPS work?",
        "How does HTTP work?",
    )

    assert result.accepted is False
    assert result.reason == ValidationReason.ENTITY_MISMATCH


def test_internally_capitalized_entity_changes_are_rejected(validator):
    result = validator.validate(
        "How do I configure mongoDB?",
        "How do I configure Redis?",
    )

    assert result.accepted is False
    assert result.reason == ValidationReason.ENTITY_MISMATCH


def test_queries_without_recognizable_entities_are_not_rejected_for_vocabulary(
    validator,
):
    result = validator.validate(
        "Can you explain how photosynthesis works?",
        "Explain photosynthesis.",
    )

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


def test_one_sided_entity_does_not_cause_vocabulary_rejection(validator):
    result = validator.validate(
        "How do I configure Redis?",
        "How do I set up the cache?",
    )

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED


def test_equivalent_queries_with_casing_and_punctuation_are_accepted(
    validator,
):
    result = validator.validate(
        "which city is the capital of FRANCE?",
        "What is the capital of France?",
    )

    assert result.accepted is True
    assert result.reason == ValidationReason.ACCEPTED