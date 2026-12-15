"""Resolving rate limits, validating rules, and the in-memory limiter."""

from __future__ import annotations

import logging
import time

import pytest

import legion
from legion import (
    InMemoryRateLimiter,
    InMemoryStore,
    Policy,
    RateLimit,
    RateLimited,
    RateLimitExceeded,
    Rule,
)
from legion.rate_limiter import OFF, ResolvedRateLimit, resolve
from legion.store import Payload
from tests.conftest import reply, run_code
from tests.support import MathAgent


class Limiter:
    async def enforce(self, agent_id, rules):
        return None


IP = {"ip": "203.0.113.42"}
OTHER_IP = {"ip": "198.51.100.7"}
EMAIL = {"email": "someone@example.com"}
POLICY = Policy(window_seconds=60, max_agents=2)
NARROW = Policy(window_seconds=1, max_agents=1)


class TestResolve:
    def test_nothing_configured_is_no_limit(self):
        assert resolve(None) == OFF
        assert resolve(RateLimit()) == OFF
        assert not OFF.active

    def test_the_configured_limiter_meets_the_rules_given_at_start(self):
        limiter = Limiter()
        legion.configure(rate_limiter=limiter)
        resolved = resolve(RateLimit(rules=[Rule(IP, POLICY)]))
        assert resolved == ResolvedRateLimit(limiter, (Rule(IP, POLICY),))
        assert resolved.active

    def test_a_limiter_given_at_start_wins(self):
        legion.configure(rate_limiter=Limiter())
        other = Limiter()
        assert resolve(RateLimit(limiter=other, rules=[Rule(IP, POLICY)])).limiter is other

    def test_a_missing_policy_is_filled_from_the_default(self):
        legion.configure(rate_limiter=Limiter(), default_policy=POLICY)
        resolved = resolve(RateLimit(rules=[Rule(IP), Rule(EMAIL, NARROW)]))
        assert resolved.rules == (Rule(IP, POLICY), Rule(EMAIL, NARROW))

    def test_a_rule_without_any_policy_is_refused(self):
        legion.configure(rate_limiter=Limiter())
        with pytest.raises(ValueError, match="expected a Policy"):
            resolve(RateLimit(rules=[Rule(IP)]))

    def test_rules_need_a_limiter(self):
        with pytest.raises(ValueError, match="rules need a limiter"):
            resolve(RateLimit(rules=[Rule(IP, POLICY)]))
        legion.configure(rate_limiter=Limiter())
        with pytest.raises(ValueError, match="rules need a limiter"):
            resolve(RateLimit(limiter=None, rules=[Rule(IP, POLICY)]))

    def test_a_limiter_without_rules_is_no_limit_with_a_warning(self, caplog):
        legion.configure(rate_limiter=Limiter())
        with caplog.at_level(logging.WARNING, logger="legion"):
            assert resolve(None) == OFF
            assert resolve(RateLimit(limiter=Limiter())) == OFF
        assert caplog.text.count("is configured but no rules were given") == 2
        assert "runs without rate limiting" in caplog.text

    def test_empty_rules_opt_out_silently(self, caplog):
        legion.configure(rate_limiter=Limiter())
        with caplog.at_level(logging.WARNING, logger="legion"):
            assert resolve(RateLimit(rules=[])) == OFF
        assert caplog.text == ""

    def test_rules_are_validated_even_without_a_limiter(self):
        with pytest.raises(ValueError, match="identity keys"):
            resolve(RateLimit(rules=[Rule({1: "x"}, POLICY)]))
        with pytest.raises(ValueError, match="window_seconds"):
            resolve(RateLimit(limiter=Limiter(), rules=[Rule(IP, Policy(window_seconds=0))]))

    def test_bad_shapes_are_refused(self):
        with pytest.raises(TypeError, match="expected rules to be a list"):
            resolve(RateLimit(rules=Rule(IP, POLICY)))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="expected a Rule in rules"):
            resolve(RateLimit(rules=[{"identity": IP}]))  # type: ignore[list-item]
        with pytest.raises(TypeError, match="expected rate_limit to be a RateLimit"):
            resolve({"rules": []})  # type: ignore[arg-type]

    def test_rules_must_agree_on_shared_identity_keys(self):
        limiter = Limiter()
        with pytest.raises(ValueError, match="disagree on 'ip'"):
            resolve(RateLimit(limiter=limiter, rules=[Rule(IP, POLICY), Rule(OTHER_IP, NARROW)]))
        same = resolve(RateLimit(limiter=limiter, rules=[Rule(IP, POLICY), Rule(IP, NARROW)]))
        assert len(same.rules) == 2

    def test_the_enclosing_agents_limit_is_inherited(self):
        limiter = Limiter()
        inherited = ResolvedRateLimit(limiter, (Rule(IP, POLICY), Rule(EMAIL, NARROW)))
        assert resolve(None, inherited) == inherited

    def test_a_parent_that_opted_out_keeps_its_subtree_unlimited_without_a_warning(self, caplog):
        legion.configure(rate_limiter=Limiter(), default_policy=POLICY)
        with caplog.at_level(logging.WARNING, logger="legion"):
            assert resolve(None, OFF) == OFF
        assert caplog.text == ""
        with pytest.raises(ValueError, match="parent agent runs without rate limiting"):
            resolve(RateLimit(rules=[Rule(IP, POLICY)]), OFF)

    def test_the_inherited_limit_wins_over_configure_and_is_overridden_by_what_is_given(self):
        limiter, other = Limiter(), Limiter()
        legion.configure(rate_limiter=other)
        inherited = ResolvedRateLimit(limiter, (Rule(IP, POLICY),))
        assert resolve(None, inherited).limiter is limiter
        replaced = resolve(RateLimit(rules=[Rule(EMAIL, NARROW)]), inherited)
        assert replaced == ResolvedRateLimit(limiter, (Rule(EMAIL, NARROW),))
        swapped = resolve(RateLimit(limiter=other), inherited)
        assert swapped == ResolvedRateLimit(other, (Rule(IP, POLICY),))


class TestPolicyAndRule:
    def test_valid_policies(self):
        Policy(
            window_seconds=1, max_agents=1, max_running_agents=1, max_tokens=10, max_evals=30
        ).validate()
        Policy(window_seconds=0.5).validate()
        Policy(
            window_seconds=1, max_agents=0, max_running_agents=0, max_tokens=0, max_evals=0
        ).validate()

    def test_a_window_must_be_positive(self):
        for window in (0, -1, "60", None, True):
            with pytest.raises(ValueError, match="window_seconds"):
                Policy(window_seconds=window).validate()  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "limit", ["max_agents", "max_running_agents", "max_tokens", "max_evals"]
    )
    def test_a_limit_must_be_a_non_negative_integer(self, limit):
        for value in (-1, "10", 1.5):
            with pytest.raises(ValueError, match=limit):
                Policy(window_seconds=1, **{limit: value}).validate()

    def test_valid_rules(self):
        Rule(IP, POLICY).validate()
        Rule({}, POLICY).validate()

    def test_invalid_rules(self):
        with pytest.raises(ValueError, match="expected identity to be a dict"):
            Rule("203.0.113.42", POLICY).validate()  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"expected identity keys to be strings, got: \[1\]"):
            Rule({1: "x"}, POLICY).validate()
        with pytest.raises(ValueError, match="expected a Policy"):
            Rule(IP).validate()
        with pytest.raises(ValueError, match="max_agents"):
            Rule(IP, Policy(window_seconds=1, max_agents=-1)).validate()


class TestInMemoryRateLimiter:
    def setup_method(self):
        self.store = InMemoryStore()
        self.limiter = InMemoryRateLimiter(self.store)

    async def denied(self, agent_id, rules):
        with pytest.raises(RateLimitExceeded) as raised:
            await self.limiter.enforce(agent_id, rules)
        return raised.value

    async def test_allows_exactly_max_agents_and_rejects_the_next(self):
        rules = [Rule(IP, Policy(window_seconds=60, max_agents=2))]
        await self.limiter.enforce("a", rules)
        await self.limiter.enforce("b", rules)
        await self.limiter.enforce("a", rules)
        error = await self.denied("c", rules)
        assert error.violations == ["max_agents"] and error.usage["agents"] == 3
        assert await self.store.get("c") is None

    async def test_a_broader_identity_counts_agents_with_more_specific_metadata(self):
        policy = Policy(window_seconds=60, max_agents=1)
        await self.limiter.enforce("a", [Rule({**IP, "tenant": "acme"}, policy)])
        await self.denied("b", [Rule(IP, policy)])
        await self.limiter.enforce("c", [Rule(OTHER_IP, policy)])

    async def test_agents_started_before_the_window_do_not_count(self):
        policy = Policy(window_seconds=0.05, max_agents=1)
        await self.limiter.enforce("a", [Rule(IP, policy)])
        time.sleep(0.06)
        await self.limiter.enforce("b", [Rule(IP, policy)])

    async def test_tokens_and_evals_are_summed_inside_the_window(self):
        now = time.time() * 1000
        await self.store.save(
            Payload(
                "a",
                ratelimit_metadata=IP,
                usage=[
                    {"total_tokens": 10, "at": now},
                    {"evals": 1, "at": now},
                    {"total_tokens": 500, "evals": 9, "at": now - 120_000},
                ],
            )
        )
        await self.limiter.enforce(
            "b", [Rule(IP, Policy(window_seconds=60, max_tokens=11, max_evals=2))]
        )
        error = await self.denied("c", [Rule(IP, Policy(window_seconds=60, max_tokens=10))])
        assert error.violations == ["max_tokens"] and error.usage["tokens"] == 10
        error = await self.denied("c", [Rule(IP, Policy(window_seconds=60, max_evals=1))])
        assert error.violations == ["max_evals"]

    async def test_zero_limits_allow_none(self):
        for policy in (
            Policy(window_seconds=60, max_agents=0),
            Policy(window_seconds=60, max_tokens=0),
            Policy(window_seconds=60, max_evals=0),
        ):
            await self.denied("a", [Rule(IP, policy)])
        await self.limiter.enforce("a", [Rule(IP, Policy(window_seconds=60))])

    async def test_the_first_violated_rule_in_order_is_reported_and_nothing_recorded(self):
        policy = Policy(window_seconds=60, max_agents=1)
        await self.limiter.enforce("a", [Rule(IP, policy), Rule(EMAIL, policy)])
        assert (await self.store.get("a")).ratelimit_metadata == {**IP, **EMAIL}
        assert (await self.denied("b", [Rule(IP, policy), Rule(EMAIL, policy)])).identity == IP
        assert (await self.denied("b", [Rule(EMAIL, policy), Rule(IP, policy)])).identity == EMAIL
        assert await self.store.get("b") is None

    async def test_running_agents_are_counted_while_they_are_alive(self, model):
        import asyncio

        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("done")

        model.answers_with(answer)
        policy = Policy(window_seconds=60, max_running_agents=1)
        limit = RateLimit(limiter=self.limiter, rules=[Rule(IP, policy)])
        first = await legion.start(MathAgent, store=self.store, agent_id="first", rate_limit=limit)
        second = await legion.start(
            MathAgent, store=self.store, agent_id="second", rate_limit=limit
        )
        first.cast("hold a slot")
        while not model.requests:
            await asyncio.sleep(0.005)
        with pytest.raises(RateLimited) as raised:
            await second.call("no slot")
        assert raised.value.violations == ["max_running_agents"]
        assert (await self.store.get("second")).status != "running"

        release.set()
        await first.stop()
        assert await second.call("slot is free") == "done"

    async def test_a_running_row_whose_agent_is_gone_holds_no_slot(self):
        await self.store.save(Payload("ghost", status="running", ratelimit_metadata=IP))
        rules = [Rule(IP, Policy(window_seconds=60, max_running_agents=1))]
        agent = await legion.start(MathAgent, store=self.store, agent_id="live")
        await self.limiter.enforce("live", rules)
        assert agent.running

    async def test_max_evals_limits_an_agents_eval_calls(self):
        limit = RateLimit(
            limiter=self.limiter, rules=[Rule(IP, Policy(window_seconds=60, max_evals=2))]
        )
        agent = await legion.start(MathAgent, store=self.store, agent_id="a", rate_limit=limit)
        await agent.eval("1")
        await agent.eval("2")
        with pytest.raises(RateLimited) as raised:
            await agent.eval("3")
        assert raised.value.violations == ["max_evals"]

    async def test_max_tokens_denies_the_turn_after_the_one_that_spent_them(self, model):
        model.answers(run_code("1 + 1", total_tokens=120), reply("never"))
        limit = RateLimit(
            limiter=self.limiter, rules=[Rule(IP, Policy(window_seconds=60, max_tokens=100))]
        )
        agent = await legion.start(MathAgent, store=self.store, agent_id="a", rate_limit=limit)
        assert await agent.call("spend") == 2
        with pytest.raises(RateLimited) as raised:
            await agent.call("denied")
        assert raised.value.violations == ["max_tokens"]
        assert len(model.requests) == 1

    async def test_usage_limits_need_the_limiters_store(self):
        for limit in ("max_tokens", "max_evals", "max_running_agents"):
            rules = [Rule(IP, Policy(window_seconds=60, **{limit: 1}))]
            for store in (None, InMemoryStore()):
                with pytest.raises(
                    ValueError, match="need the agent's store to be the limiter's store"
                ):
                    await legion.start(
                        MathAgent,
                        store=store,
                        rate_limit=RateLimit(limiter=self.limiter, rules=rules),
                    )
        rules = [Rule(IP, Policy(window_seconds=60, max_agents=1))]
        await legion.start(MathAgent, rate_limit=RateLimit(limiter=self.limiter, rules=rules))

    async def test_token_and_eval_limits_need_usage_tracking(self):
        legion.configure(track_usage=False)
        rules = [Rule(IP, Policy(window_seconds=60, max_evals=1))]
        with pytest.raises(ValueError, match="need usage tracking"):
            await legion.start(
                MathAgent, store=self.store, rate_limit=RateLimit(limiter=self.limiter, rules=rules)
            )
