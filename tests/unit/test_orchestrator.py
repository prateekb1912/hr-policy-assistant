from src.config import AgentName, Intent


def test_action_message_routes_to_action_agent(orchestrator):
    resp = orchestrator.run("apply 3 days leave from June 15")

    assert resp.intent == Intent.ACTION
    assert resp.trace[0].agent == AgentName.ROUTER
    assert resp.trace[-1].agent == AgentName.ACTION_AGENT


def test_policy_message_routes_to_policy_agent(orchestrator):
    resp = orchestrator.run("what is the maternity leave policy")

    assert resp.intent == Intent.POLICY
    assert resp.trace[-1].agent == AgentName.POLICY_AGENT


def test_trace_records_every_step(orchestrator):
    resp = orchestrator.run("hello there")

    assert [s.agent for s in resp.trace] == [AgentName.ROUTER, AgentName.POLICY_AGENT]
    assert all(s.latency_ms >= 0 for s in resp.trace)


def test_session_id_is_carried_through(orchestrator):
    resp = orchestrator.run("hello", session_id="abc-123")

    assert resp.session_id == "abc-123"
