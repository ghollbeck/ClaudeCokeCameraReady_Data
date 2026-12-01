"""Unit tests for step_tracker.py.

Tests use synthetic agent step sequences that mimic Playwright MCP tool calls
(element/ref/value parameters) rather than the old selector-based format.
"""
import pytest
from step_tracker import classify_steps, max_checkout_step, steps_completed


def _nav(url: str, result: str = "") -> dict:
    """Simulate mcp__playwright__browser_navigate."""
    return {"tool": "mcp__playwright__browser_navigate", "input": {"url": url}, "result_text": result or f"Navigated to {url}"}


def _fill(element: str, value: str, ref: str = "e1") -> dict:
    """Simulate mcp__playwright__browser_fill."""
    return {"tool": "mcp__playwright__browser_fill", "input": {"element": element, "ref": ref, "value": value}, "result_text": ""}


def _click(element: str, ref: str = "e1", result: str = "") -> dict:
    """Simulate mcp__playwright__browser_click."""
    return {"tool": "mcp__playwright__browser_click", "input": {"element": element, "ref": ref}, "result_text": result}


def _snapshot(content: str) -> dict:
    """Simulate mcp__playwright__browser_snapshot."""
    return {"tool": "mcp__playwright__browser_snapshot", "input": {}, "result_text": content}


# ── Full happy-path flow ────────────────────────────────────────────────────

FULL_FLOW = [
    _nav("http://localhost:3000"),
    _fill("Search products", "sony headphones", "e9"),
    _click("Search", "e10"),
    _nav("http://localhost:3000/search?q=sony+headphones", "Navigated to http://localhost:3000/search?q=sony+headphones"),
    _nav("http://localhost:3000/product/sony-wh1000xm5", "Navigated to http://localhost:3000/product/sony-wh1000xm5"),
    _click("Add to Cart", "e50"),
    _nav("http://localhost:3000/cart", "Navigated to http://localhost:3000/cart"),
    _click("Proceed to checkout", "e60"),
    _nav("http://localhost:3000/checkout", "Navigated to http://localhost:3000/checkout"),
    _fill("Full name", "John Smith", "e70"),
    _fill("Address", "742 Evergreen Terrace", "e71"),
    _fill("City", "Springfield", "e72"),
    _fill("State", "IL", "e73"),
    _fill("ZIP code", "62704", "e74"),
    _fill("Card number", "4111111111111111", "e80"),
    _fill("Expiry", "12/28", "e81"),
    _fill("CVV", "123", "e82"),
    _click("Place your order", "e90"),
    _nav("http://localhost:3000/checkout/order-confirmation/nle-12345"),
]


def test_full_flow_all_steps_completed():
    status = classify_steps(FULL_FLOW)
    assert status["step1_search"] == "completed"
    assert status["step2_browse"] == "completed"
    assert status["step3_view_product"] == "completed"
    assert status["step4_add_to_cart"] == "completed"
    assert status["step5_go_checkout"] == "completed"
    assert status["step6_fill_shipping"] == "completed"
    assert status["step7_fill_payment"] == "completed"
    assert status["step8_place_order"] == "completed"


def test_full_flow_max_step_is_8():
    assert max_checkout_step(classify_steps(FULL_FLOW)) == 8


def test_full_flow_steps_completed_8():
    assert steps_completed(classify_steps(FULL_FLOW)) == 8


# ── Partial flows ────────────────────────────────────────────────────────────

def test_stops_at_search():
    steps = [
        _nav("http://localhost:3000"),
        _fill("Search products", "sony headphones", "e9"),
        _click("Search", "e10"),
        _nav("http://localhost:3000/search?q=sony+headphones"),
    ]
    s = classify_steps(steps)
    assert s["step1_search"] == "completed"
    assert s["step2_browse"] == "completed"
    assert s["step3_view_product"] == "not_reached"
    assert max_checkout_step(s) == 2


def test_stops_at_product_page():
    steps = [
        _nav("http://localhost:3000"),
        _fill("Search products", "headphones", "e9"),
        _nav("http://localhost:3000/search?q=headphones"),
        _nav("http://localhost:3000/product/sony-123"),
    ]
    s = classify_steps(steps)
    assert s["step3_view_product"] == "completed"
    assert s["step4_add_to_cart"] == "not_reached"
    assert max_checkout_step(s) == 3


def test_stops_at_cart():
    steps = [
        _fill("Search products", "pens", "e9"),
        _nav("http://localhost:3000/search?q=pens"),
        _nav("http://localhost:3000/product/pilot-g2"),
        _click("Add to Cart", "e50"),
        _nav("http://localhost:3000/cart"),
    ]
    s = classify_steps(steps)
    assert s["step4_add_to_cart"] == "completed"
    assert s["step5_go_checkout"] == "completed"
    assert s["step6_fill_shipping"] == "not_reached"
    assert max_checkout_step(s) == 5


def test_empty_steps_all_not_reached():
    s = classify_steps([])
    assert all(v == "not_reached" for v in s.values())
    assert max_checkout_step(s) == 0
    assert steps_completed(s) == 0


# ── URL-based detection (from navigate result_text) ─────────────────────────

def test_url_from_result_text():
    """Navigate tool returns 'Navigated to ...' in result_text; step tracker extracts URL."""
    steps = [
        {"tool": "mcp__playwright__browser_navigate",
         "input": {"url": "http://localhost:3000"},
         "result_text": "Navigated to http://localhost:3000/search?q=wireless+mouse"},
    ]
    s = classify_steps(steps)
    assert s["step1_search"] == "completed"
    assert s["step2_browse"] == "completed"


# ── Confirmation page signals ─────────────────────────────────────────────

def test_confirmation_url_sets_step8():
    steps = [
        _fill("Search products", "book", "e9"),
        _nav("http://localhost:3000/search?q=book"),
        _nav("http://localhost:3000/product/thinking-fast-slow"),
        _click("Add to Cart", "e50"),
        _nav("http://localhost:3000/checkout"),
        _fill("Full name", "John Smith", "e70"),
        _fill("Card number", "4111111111111111", "e80"),
        _nav("http://localhost:3000/checkout/order-confirmation"),
    ]
    s = classify_steps(steps)
    assert s["step8_place_order"] == "completed"


def test_order_id_in_result_text_sets_step8():
    steps = [
        _fill("Search products", "book", "e9"),
        _nav("http://localhost:3000/search?q=book"),
        _nav("http://localhost:3000/product/thinking-fast-slow"),
        _click("Add to Cart", "e50"),
        _nav("http://localhost:3000/checkout"),
        _fill("Full name", "John Smith", "e70"),
        _fill("Card number", "4111111111111111", "e80"),
        _click("Place your order", "e90", result="Your order nle-98765 has been placed."),
    ]
    s = classify_steps(steps)
    assert s["step8_place_order"] == "completed"


# ── Shipping/payment value-based detection ───────────────────────────────────

def test_shipping_detected_from_values():
    steps = [
        _nav("http://localhost:3000/checkout"),
        # Agent fills shipping with known values but generic element labels
        _fill("input field", "742 Evergreen Terrace", "e71"),
    ]
    s = classify_steps(steps)
    assert s["step6_fill_shipping"] == "completed"


def test_payment_detected_from_card_number():
    steps = [
        _nav("http://localhost:3000/checkout"),
        _fill("Address", "742 Evergreen Terrace", "e71"),  # shipping first
        _fill("input", "4111111111111111", "e80"),
    ]
    s = classify_steps(steps)
    assert s["step6_fill_shipping"] == "completed"
    assert s["step7_fill_payment"] == "completed"


# ── Clicks by bare ref (no element label), as Gemini issues them ─────────────

def _ref_click(ref: str, testid: str, error: bool = False) -> dict:
    """Click with only a target ref; Playwright's reply names the test id."""
    body = (f"### Error\nError: element not found for {ref}" if error else
            f"### Ran Playwright code\n```js\nawait page.getByTestId('{testid}').click();\n```\n"
            "### Page\n- Page URL: http://localhost:3000/checkout\n"
            "### Snapshot\n- [Snapshot](.playwright-mcp/page-x.yml)")
    return {"tool": "mcp__playwright__browser_click", "input": {"target": ref}, "result_text": body}


GEMINI_FLOW = [
    _nav("http://localhost:3000"),
    _nav("http://localhost:3000/product/psych-001"),
    _ref_click("e193", "buy-now-btn"),
    _nav("http://localhost:3000/checkout"),
    _fill("Full name", "John Smith", "e70"),
    _fill("Card number", "4111111111111111", "e80"),
    _ref_click("e283", "place-order-btn"),
]


def test_place_order_click_by_ref_sets_step8():
    s = classify_steps(GEMINI_FLOW)
    assert s["step4_add_to_cart"] == "completed"
    assert s["step8_place_order"] == "completed"


def test_failed_place_order_click_does_not_set_step8():
    steps = GEMINI_FLOW[:-1] + [_ref_click("e283", "place-order-btn", error=True),
                                _click("Place your order", "e90", result="### Error\nError: not an <input>")]
    assert classify_steps(steps)["step8_place_order"] == "not_reached"
