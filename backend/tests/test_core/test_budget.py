"""Tests for the budget control module."""

import pytest
from pydantic import ValidationError

from app.core.budget import MODEL_COSTS, TokenBudget


# ---------------------------------------------------------------------------
# Token tracking accuracy
# ---------------------------------------------------------------------------


class TestTokenTracking:
    def test_single_record(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=500, output_tokens=200)
        assert b.used_tokens == 700

    def test_multiple_records_accumulate(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-flash", input_tokens=1000, output_tokens=500)
        b.record("glm-4-flash", input_tokens=800, output_tokens=300)
        assert b.used_tokens == 2600

    def test_log_entries_stored(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=100, output_tokens=50)
        assert len(b.token_log) == 1
        entry = b.token_log[0]
        assert entry["model"] == "glm-4-plus"
        assert entry["input_tokens"] == 100
        assert entry["output_tokens"] == 50

    def test_unknown_model_raises(self):
        b = TokenBudget()
        with pytest.raises(ValueError, match="Unknown model"):
            b.record("nonexistent-model", input_tokens=10, output_tokens=10)

    def test_mixed_models(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=1000, output_tokens=500)
        b.record("glm-4-flash", input_tokens=2000, output_tokens=1000)
        assert b.used_tokens == 4500
        assert len(b.token_log) == 2


# ---------------------------------------------------------------------------
# Budget exhaustion detection
# ---------------------------------------------------------------------------


class TestBudgetExhaustion:
    def test_not_exhausted_initially(self):
        b = TokenBudget(max_total_tokens=1000)
        assert b.is_exhausted() is False

    def test_not_exhausted_under_budget(self):
        b = TokenBudget(max_total_tokens=1000)
        b.record("glm-4-flash", input_tokens=400, output_tokens=100)
        assert b.is_exhausted() is False

    def test_exhausted_at_exact_limit(self):
        b = TokenBudget(max_total_tokens=500)
        b.record("glm-4-flash", input_tokens=400, output_tokens=100)
        assert b.is_exhausted() is True

    def test_exhausted_over_budget(self):
        b = TokenBudget(max_total_tokens=100)
        b.record("glm-4-flash", input_tokens=80, output_tokens=30)
        assert b.is_exhausted() is True

    def test_remaining_goes_to_zero(self):
        b = TokenBudget(max_total_tokens=200)
        b.record("glm-4-flash", input_tokens=150, output_tokens=50)
        assert b.remaining() == 0

    def test_remaining_stays_at_zero_past_budget(self):
        b = TokenBudget(max_total_tokens=100)
        b.record("glm-4-flash", input_tokens=80, output_tokens=30)
        assert b.remaining() == 0

    def test_remaining_positive_under_budget(self):
        b = TokenBudget(max_total_tokens=1000)
        b.record("glm-4-flash", input_tokens=300, output_tokens=100)
        assert b.remaining() == 600


# ---------------------------------------------------------------------------
# Cost calculation correctness
# ---------------------------------------------------------------------------


class TestCostCalculation:
    def test_single_call_cost_glm4_plus(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=1000, output_tokens=500)
        expected = 1000 * 0.014 / 1000 + 500 * 0.044 / 1000
        assert abs(b.total_cost_yuan - expected) < 1e-8

    def test_single_call_cost_glm4_flash(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-flash", input_tokens=1000, output_tokens=500)
        expected = 1000 * 0.001 / 1000 + 500 * 0.004 / 1000
        assert abs(b.total_cost_yuan - expected) < 1e-8

    def test_accumulated_cost_multiple_calls(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=1000, output_tokens=500)
        b.record("glm-4-flash", input_tokens=2000, output_tokens=1000)
        cost1 = 1000 * 0.014 / 1000 + 500 * 0.044 / 1000
        cost2 = 2000 * 0.001 / 1000 + 1000 * 0.004 / 1000
        assert abs(b.total_cost_yuan - (cost1 + cost2)) < 1e-7

    def test_zero_tokens_zero_cost(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=0, output_tokens=0)
        assert b.total_cost_yuan == 0.0

    def test_model_costs_constants(self):
        assert MODEL_COSTS["glm-4-plus"]["input"] == 0.014
        assert MODEL_COSTS["glm-4-plus"]["output"] == 0.044
        assert MODEL_COSTS["glm-4-flash"]["input"] == 0.001
        assert MODEL_COSTS["glm-4-flash"]["output"] == 0.004


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------


class TestSummary:
    def test_empty_summary(self):
        b = TokenBudget(max_total_tokens=50_000)
        s = b.summary()
        assert s["total_tokens"] == 0
        assert s["max_total_tokens"] == 50_000
        assert s["remaining_tokens"] == 50_000
        assert s["total_cost_yuan"] == 0.0
        assert s["per_model"] == {}

    def test_summary_single_model(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=1000, output_tokens=500)
        s = b.summary()
        assert s["total_tokens"] == 1500
        assert s["remaining_tokens"] == 98_500
        assert "glm-4-plus" in s["per_model"]
        m = s["per_model"]["glm-4-plus"]
        assert m["input_tokens"] == 1000
        assert m["output_tokens"] == 500
        assert m["calls"] == 1

    def test_summary_multiple_models(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=1000, output_tokens=500)
        b.record("glm-4-flash", input_tokens=2000, output_tokens=1000)
        s = b.summary()
        assert len(s["per_model"]) == 2
        assert s["per_model"]["glm-4-plus"]["calls"] == 1
        assert s["per_model"]["glm-4-flash"]["calls"] == 1
        assert s["total_tokens"] == 4500

    def test_summary_aggregates_multiple_calls_same_model(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-flash", input_tokens=100, output_tokens=50)
        b.record("glm-4-flash", input_tokens=200, output_tokens=100)
        s = b.summary()
        m = s["per_model"]["glm-4-flash"]
        assert m["calls"] == 2
        assert m["input_tokens"] == 300
        assert m["output_tokens"] == 150

    def test_summary_cost_matches_total(self):
        b = TokenBudget(max_total_tokens=100_000)
        b.record("glm-4-plus", input_tokens=1000, output_tokens=500)
        b.record("glm-4-flash", input_tokens=2000, output_tokens=1000)
        s = b.summary()
        per_model_total = sum(m["cost"] for m in s["per_model"].values())
        assert abs(s["total_cost_yuan"] - per_model_total) < 1e-7


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_zero_token_record(self):
        b = TokenBudget(max_total_tokens=1000)
        b.record("glm-4-flash", input_tokens=0, output_tokens=0)
        assert b.used_tokens == 0
        assert b.total_cost_yuan == 0.0
        assert b.remaining() == 1000
        assert b.is_exhausted() is False

    def test_exactly_at_budget(self):
        b = TokenBudget(max_total_tokens=500)
        b.record("glm-4-flash", input_tokens=300, output_tokens=200)
        assert b.used_tokens == 500
        assert b.remaining() == 0
        assert b.is_exhausted() is True

    def test_over_budget_still_records(self):
        """Recording past budget should still work (hard limit enforced by caller)."""
        b = TokenBudget(max_total_tokens=100)
        b.record("glm-4-flash", input_tokens=80, output_tokens=40)
        assert b.used_tokens == 120
        assert b.is_exhausted() is True
        assert b.remaining() == 0

    def test_default_budget_constant(self):
        from app.core.budget import DEFAULT_BUDGET

        assert DEFAULT_BUDGET.max_total_tokens == 200_000
        assert DEFAULT_BUDGET.used_tokens == 0

    def test_fresh_instance_each_time(self):
        """Ensure DEFAULT_BUDGET is not accidentally shared."""
        from app.core.budget import DEFAULT_BUDGET

        before = DEFAULT_BUDGET.used_tokens
        # DEFAULT_BUDGET is a module-level constant; mutating it is a code smell
        # but we verify the class itself creates independent instances
        b1 = TokenBudget(max_total_tokens=100)
        b2 = TokenBudget(max_total_tokens=200)
        b1.record("glm-4-flash", input_tokens=10, output_tokens=5)
        assert b1.used_tokens == 15
        assert b2.used_tokens == 0
        assert DEFAULT_BUDGET.used_tokens == before
