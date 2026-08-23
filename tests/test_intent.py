import pytest

from pico.voice.intent import RuleIntentParser

CASES = [
    ("stop!", "stop", ""),
    ("freeze", "stop", ""),
    ("explore for a bit", "explore", ""),
    ("go to the red cup please", "goto", "red cup"),
    ("drive to the office", "goto", "office"),
    ("find my keyboard", "find", "keyboard"),
    ("look for the plant", "find", "plant"),
    ("where is the plant?", "where", "plant"),
    ("this is the office", "remember", "office"),
    ("come back home", "home", ""),
    ("what do you see", "report", ""),
    ("wipe your memory", "forget", ""),
    ("help", "help", ""),
]


@pytest.mark.parametrize("text,action,target", CASES)
def test_rule_parser(text, action, target):
    intent = RuleIntentParser().parse(text)
    assert (intent.action, intent.target) == (action, target)


def test_unparseable_speech_is_not_guessed_at():
    assert RuleIntentParser().parse("sing me a song").action == "unknown"


def test_empty_speech_is_ignored():
    assert RuleIntentParser().parse("   ").action == "none"
