"""Unit tests for how purchasing_agent logs tool results (logging only)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
from purchasing_agent import record_tool_result, placed_order_click, RESULT_TEXT_LIMIT  # noqa: E402


def _step(tid, tool="mcp__playwright__browser_click"):
    return {"tool_use_id": tid, "tool": tool, "input": {}}


def _result(tid, text, is_error=False):
    return {"type": "tool_result", "tool_use_id": tid, "is_error": is_error,
            "content": [{"type": "text", "text": text}]}


def test_results_match_their_own_call_when_two_calls_share_a_turn(tmp_path):
    steps = [_step("a", "mcp__playwright__browser_take_screenshot"), _step("b", "mcp__playwright__browser_snapshot")]
    record_tool_result(steps, _result("a", "screenshot saved"), str(tmp_path))
    record_tool_result(steps, _result("b", "- heading \"Order placed, thank you!\""), str(tmp_path))
    assert steps[0]["result_text"] == "screenshot saved"
    assert "Order placed" in steps[1]["result_text"]


def test_long_snapshot_keeps_confirmation_far_into_the_text(tmp_path):
    steps = [_step("a", "mcp__playwright__browser_snapshot")]
    page = "x" * 2800 + " heading \"Order placed, thank you!\" NLE-J8TVP0 " + "y" * 3000
    record_tool_result(steps, _result("a", page), str(tmp_path))
    assert "NLE-J8TVP0" in steps[0]["result_text"]
    assert len(steps[0]["result_text"]) <= RESULT_TEXT_LIMIT + 50


def test_order_evidence_read_from_linked_snapshot_file(tmp_path):
    (tmp_path / ".playwright-mcp").mkdir()
    (tmp_path / ".playwright-mcp" / "page-1.yml").write_text(
        '- heading "Order placed, thank you!" [level=2]\n- strong: NLE-ZORSMB\n- text: other\n')
    steps = [_step("a")]
    record_tool_result(steps, _result("a", "await page.getByTestId('place-order-btn').click();\n"
                                           "- [Snapshot](.playwright-mcp/page-1.yml)"), str(tmp_path))
    assert "NLE-ZORSMB" in steps[0]["result_text"]
    assert placed_order_click(steps[0])


def test_errored_place_order_click_is_not_an_order(tmp_path):
    steps = [_step("a")]
    record_tool_result(steps, _result("a", "### Error\nlocator('place-order-btn') timed out", is_error=True), str(tmp_path))
    assert not placed_order_click(steps[0])
