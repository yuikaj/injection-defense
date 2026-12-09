"""The model that actually answered is recorded per call and survives the cache."""
from injectiondefense.runner import MODELS_BY_NAME, TokenRunner


def test_study_names_available_and_old_names_unchanged():
    assert MODELS_BY_NAME["sonnet55"] == "claude-sonnet-5-5"
    assert MODELS_BY_NAME["haiku"] == "claude-haiku-4-5-20251001"


def test_model_recorded_and_cached(tmp_path):
    r = TokenRunner(tmp_path)

    def fake(prompt):
        r._last.model = "claude-opus-5-5"
        return ("YES", 0.01, 10, 2, None)

    r._invoke_usage = fake
    first = r.complete("p")
    r._invoke_usage = lambda p: (_ for _ in ()).throw(AssertionError("called"))
    again = r.complete("p")
    assert first.model == again.model == "claude-opus-5-5" and again.cached
