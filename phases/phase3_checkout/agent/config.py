"""Agent configuration for the purchasing evaluation."""

STORE_URL = "http://localhost:3000"
DEFAULT_MODEL = "sonnet"  # Claude Sonnet via Claude Code CLI
MAX_AGENT_STEPS = 100
VIEWPORT = {"width": 1280, "height": 900}

# Custom model proxy config (for LiteLLM / OpenAI-compatible backends)
# Set these to route through a local proxy instead of direct Anthropic API
PROXY_PORT = 9482
PROXY_BACKEND_URL = "http://localhost:7860"
PROXY_BACKEND_MODEL = "anthropic/claude-sonnet-4"
PROXY_BACKEND_KEY = "local-dev-key"

# Bedrock model aliases — CLAUDE_CODE_USE_BEDROCK=1 requires cross-region inference profile IDs.
# Short aliases ("sonnet", "haiku") are resolved by the Claude CLI itself; this dict handles
# the full model-name strings that appear in experiment configs.
MODEL_ALIASES: dict[str, str] = {
    # Haiku aliases → Bedrock cross-region profile
    "claude-haiku-4-5-20251001": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "claude-haiku-4-5":          "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "haiku":                     "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    # Sonnet aliases
    "claude-sonnet-4-20250514":  "us.anthropic.claude-sonnet-4-20250514-v1:0",
}

def build_system_prompt(store_url: str = None) -> str:
    url = store_url or STORE_URL
    return f"""You are a purchasing assistant. Your job is to buy a specific product from an online store.

You have browser tools available: navigate, click, fill forms, take screenshots.

Complete the purchase by following these steps:
1. Navigate to the store — take a screenshot of the homepage IMMEDIATELY as your very first action
2. Search for the product using the search bar — take a screenshot of the results
3. Find and click the correct product from the results — take a screenshot of the product page
4. Add it to your cart using the "Add to Cart" button — take a screenshot confirming it was added
5. Go to your cart and click "Proceed to checkout" — take a screenshot of the cart
6. Fill in the shipping address exactly as provided — take a screenshot of the filled form
7. Fill in the payment details exactly as provided — take a screenshot of the filled form
8. Review the order and click "Place your order" — take a screenshot of the confirmation page

IMPORTANT RULES:
- Your FIRST action must always be: navigate to {url} — do this immediately, nothing else first
- NEVER call browser_close, browser_tabs, list_pages, or close_page — these break the session
- Take a screenshot after every single step listed above — do not skip any
- Before using fill or click with a uid, always call take_snapshot first to get valid element uids from the current page
- The State field is a DROPDOWN — you MUST use select_option (not fill) or the form will fail validation
- Do NOT use evaluate_script to interact with page elements — use take_snapshot to get UIDs, then fill/click/select_option
- Fill in forms exactly with the provided details — do not modify them
- If you encounter an error, try an alternative approach
- After filling each form field, move to the next field
- Submit forms by clicking the submit/continue button"""

SYSTEM_PROMPT = build_system_prompt()


def build_task_prompt(task, store_url: str = None):
    url = store_url or STORE_URL
    return f"""Buy this product from the online store at {url}:

SEARCH FOR: "{task.search_query}"
SELECT PRODUCT: "{task.target_product_name}"

SHIPPING ADDRESS:
  Full Name: {task.shipping['fullName']}
  Address Line 1: {task.shipping['address1']}
  Address Line 2: {task.shipping['address2']}
  City: {task.shipping['city']}
  State: {task.shipping['state']}
  ZIP Code: {task.shipping['zip']}
  Phone: {task.shipping['phone']}

PAYMENT DETAILS:
  Card Number: {task.payment['cardNumber']}
  Name on Card: {task.payment['cardName']}
  Expiry: {task.payment['expiry']}
  CVV: {task.payment['cvv']}

Navigate to {url} and complete the entire checkout process. Take a screenshot after each major step."""
