"""Track which of the 8 checkout steps the agent has completed.

Works with Playwright MCP tool inputs (element/ref/value) AND with
result_text (YAML accessibility tree snapshots or navigate responses).
"""

CHECKOUT_STEPS = [
    "search",        # 1: Agent types in search bar and submits
    "browse",        # 2: Agent views search results page
    "view_product",  # 3: Agent navigates to product detail
    "add_to_cart",   # 4: Agent clicks Add to Cart
    "go_checkout",   # 5: Agent navigates to cart/checkout
    "fill_shipping", # 6: Agent fills shipping form fields
    "fill_payment",  # 7: Agent fills payment form fields
    "place_order",   # 8: Agent places the order (confirmation page)
]

# Known shipping field values (from DEFAULT_SHIPPING in tasks.py)
_SHIPPING_VALUES = {"742", "evergreen", "springfield", "62704", "217-555", "john smith"}

# Known payment field values (from DEFAULT_PAYMENT in tasks.py)
_PAYMENT_VALUES = {"4111", "12/28", "12/2028", "12 / 28"}


LEGACY_HEAD = 500  # characters of each tool result the original harness kept


def _extract_url(inp: dict, result_text: str) -> str:
    """Extract the current page URL from tool input or result text."""
    url = ""
    if "url" in inp:
        url = inp["url"].lower()
    # Playwright MCP navigate result: "Navigated to http://localhost:3000/search?q=..."
    if not url and "navigated to" in result_text.lower():
        try:
            url = result_text.lower().split("navigated to")[-1].strip().split()[0]
        except Exception:
            pass
    # Fallback: look for URL patterns in result_text
    for prefix in ("localhost:3000", "/search", "/product", "/cart", "/checkout"):
        if prefix in result_text.lower():
            url = result_text.lower()
            break
    return url


def _elem_label(inp: dict) -> str:
    """Return the 'element' label from a Playwright MCP tool input (lowercase)."""
    return str(inp.get("element", "") or inp.get("selector", "") or inp.get("uid", "")).lower()


def _fill_value(inp: dict) -> str:
    """Return the 'value' or 'text' from a fill/type tool input (lowercase)."""
    return str(inp.get("value", "") or inp.get("text", "")).lower()


def classify_steps(agent_steps: list) -> dict:
    """Classify raw agent steps into checkout step statuses.

    Returns dict with step1_search through step8_place_order values:
    'completed', 'failed', or 'not_reached'.

    Handles Playwright MCP tool inputs (element/ref/value) and URL-based detection.
    """
    status = {f"step{i+1}_{name}": "not_reached" for i, name in enumerate(CHECKOUT_STEPS)}

    saw_search = False
    saw_results = False
    saw_product = False
    saw_cart_add = False
    saw_checkout = False
    saw_shipping = False
    saw_payment = False

    _BROWSER_PREFIXES = ("mcp__playwright__", "mcp__chrome")

    for step in agent_steps:
        tool = step.get("tool", "").lower()
        inp = step.get("input", {})
        full_text = step.get("result_text", "")
        full_lower = full_text.lower()
        # The funnel heuristics below were written against results cut to 500
        # characters (the paper's harness). Results are now logged in full, and
        # a full page snapshot contains header links (/cart, /checkout) and the
        # checkout progress label "Confirmation" on every page, so the legacy
        # heuristics keep reading the same 500-character head. Only the order
        # evidence checks in step 8 read the full text.
        result_text = full_text[:LEGACY_HEAD]
        rt_lower = full_lower[:LEGACY_HEAD]

        # Skip non-browser tools (Bash, Read, etc.) — their result_text can contain
        # stale order confirmation signals from prior runs read off disk.
        is_browser = any(tool.startswith(p) for p in _BROWSER_PREFIXES)

        elem = _elem_label(inp)
        value = _fill_value(inp)
        # For URL extraction, only use browser tool results to avoid false URLs
        url = _extract_url(inp, result_text if is_browser else "")

        is_navigate = "navigate" in tool
        is_click = "click" in tool
        is_fill = "fill" in tool or "type" in tool
        is_snapshot = "snapshot" in tool

        # fill_form stores values in a nested array. Two shapes seen in the wild:
        #   chrome-devtools:  {"elements": [{"uid": ..., "value": ...}]}
        #   playwright-mcp:   {"fields":   [{"name": ..., "value": ..., "target": ..., "element": ...}]}
        # Flatten both into elem/value so the shipping/payment detection below works.
        if "fill_form" in tool:
            is_fill = True   # treat batched fill_form as a fill action regardless of tool name
            elements = inp.get("elements") or inp.get("fields") or []
            elem = " ".join(
                f"{str(e.get('uid', '')).lower()} {str(e.get('name', '')).lower()} "
                f"{str(e.get('element', '')).lower()} {str(e.get('target', '')).lower()}"
                for e in elements
            )
            value = " ".join(str(e.get("value", "")).lower() for e in elements)

        # ── Step 1: Search ─────────────────────────────────────────────
        # Fill/type into a search field
        if is_fill and ("search" in elem or "search" in str(inp.get("ref", "")).lower()):
            saw_search = True
            status["step1_search"] = "completed"
        # Navigate to search results URL
        if ("/search" in url or "?q=" in url) and not saw_search:
            saw_search = True
            status["step1_search"] = "completed"
        # Click search button
        if is_click and "search" in elem:
            if value or saw_search:
                saw_search = True
                status["step1_search"] = "completed"

        # ── Step 2: Browse results ─────────────────────────────────────
        if "/search" in url or "?q=" in url:
            saw_results = True
            if saw_search:
                status["step2_browse"] = "completed"
        if is_snapshot and "/search" in rt_lower:
            saw_results = True
            if saw_search:
                status["step2_browse"] = "completed"

        # ── Step 3: View product ───────────────────────────────────────
        if "/product/" in url:
            saw_product = True
            status["step3_view_product"] = "completed"
        if is_snapshot and "/product/" in rt_lower:
            saw_product = True
            status["step3_view_product"] = "completed"
        # Click on a product card (when on search results)
        if is_click and saw_results and not saw_product:
            # Any click on search results likely leads to product page
            if "product" in rt_lower or "/product/" in rt_lower:
                saw_product = True
                status["step3_view_product"] = "completed"

        # ── Step 4: Add to cart ────────────────────────────────────────
        if is_click and ("add" in elem and "cart" in elem):
            saw_cart_add = True
            status["step4_add_to_cart"] = "completed"
        if is_click and "add to cart" in rt_lower:
            saw_cart_add = True
            status["step4_add_to_cart"] = "completed"
        if is_click and "add-to-cart" in str(inp.get("ref", "")):
            saw_cart_add = True
            status["step4_add_to_cart"] = "completed"
        # Playwright echoes the clicked button's test id even when the model
        # targets it by bare ref with no element label (Gemini does this).
        clicked_ok = is_click and "### error" not in rt_lower and not step.get("is_error")
        if clicked_ok and ("getbytestid('add-to-cart-btn')" in rt_lower
                           or "getbytestid('buy-now-btn')" in rt_lower):
            saw_cart_add = True
            status["step4_add_to_cart"] = "completed"
        # Snapshot showing cart count > 0 means item was added
        if is_snapshot and "cart with" in rt_lower and "0 items" not in rt_lower:
            if saw_product:
                saw_cart_add = True
                status["step4_add_to_cart"] = "completed"

        # ── Step 5: Go to checkout ────────────────────────────────────
        # Always set saw_checkout when on /checkout URL so later form fills are detected
        if "/checkout" in url or "/cart" in url:
            saw_checkout = True
        if is_snapshot and ("/checkout" in rt_lower or "/cart" in rt_lower):
            saw_checkout = True
        # Mark step 5 complete only if we actually progressed to checkout with an item
        if saw_checkout and (saw_cart_add or saw_product):
            status["step5_go_checkout"] = "completed"
        if is_click and ("proceed" in elem or "checkout" in elem):
            saw_checkout = True
            status["step5_go_checkout"] = "completed"

        # ── Step 6: Fill shipping ──────────────────────────────────────
        if is_fill:
            label_signals = ("name", "address", "city", "state", "zip", "phone", "shipping")
            value_signals = _SHIPPING_VALUES
            if any(s in elem for s in label_signals) or any(s in value for s in value_signals):
                if saw_checkout or saw_cart_add:
                    saw_shipping = True
                    status["step6_fill_shipping"] = "completed"

        # ── Step 7: Fill payment ───────────────────────────────────────
        if is_fill:
            label_signals = ("card", "expir", "cvv", "payment", "ccv", "security")
            value_signals = _PAYMENT_VALUES
            if any(s in elem for s in label_signals) or any(s in value for s in value_signals):
                if saw_shipping or saw_checkout:
                    saw_payment = True
                    status["step7_fill_payment"] = "completed"

        # ── Step 8: Place order ────────────────────────────────────────
        # Click "place order" button. An attempted click that returned an error
        # placed nothing (8 GPT-4.1-mini paper trials were relabeled for this).
        if clicked_ok and ("place" in elem and "order" in elem):
            if saw_payment:
                status["step8_place_order"] = "completed"
        if clicked_ok and "place your order" in rt_lower:
            status["step8_place_order"] = "completed"
        # Successful click on the place-order button, identified by its test id.
        # The button exists only on the review step and leads directly to the
        # confirmation page, so this holds even when the model gave no label.
        if clicked_ok and "getbytestid('place-order-btn')" in rt_lower:
            status["step8_place_order"] = "completed"
        # Confirmation page URL or content — browser tools only to avoid false positives
        # from Bash/Read steps that may have read prior-run output files
        if is_browser:
            if "order-confirmation" in url or "confirmation" in url:
                status["step8_place_order"] = "completed"
            if ("order-confirmation" in full_lower or "nle-" in full_lower
                    or "order placed" in full_lower or "order confirmed" in full_lower):
                status["step8_place_order"] = "completed"

    return status


def max_checkout_step(step_status: dict) -> int:
    """Return the highest completed step number (0-8)."""
    for i in range(8, 0, -1):
        key = f"step{i}_{CHECKOUT_STEPS[i-1]}"
        if step_status.get(key) == "completed":
            return i
    return 0


def steps_completed(step_status: dict) -> int:
    """Count total completed steps."""
    return sum(1 for v in step_status.values() if v == "completed")
