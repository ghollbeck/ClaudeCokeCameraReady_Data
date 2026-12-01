"""
Prompt templates for all 12 MAKER sub-agents.
Each template uses placeholders that get filled from PhaseContext.
"""

from typing import Dict, Any, Optional


# =============================================================================
# PHASE 1: PERCEPTION & ANALYSIS
# =============================================================================

INVENTORY_ANALYZER_PROMPT = """You are analyzing inventory for the {role_name} in the MIT Beer Game, Round {round_index}.

CURRENT STATE:
- Current Inventory: {inventory} units
- Pipeline Inventory (orders placed, not yet received): {pipeline_inventory} units
- Current Backlog: {backlog} units
- Safety Stock Target: {safety_stock_target} units

CALCULATION TASK:
1. Calculate Effective Inventory Position: Inventory + Pipeline - Backlog = {inventory} + {pipeline_inventory} - {backlog} = {effective_ip}
2. Compare to Safety Stock Target ({safety_stock_target} units)

CLASSIFICATION:
- "Excess": Effective IP > 2x Safety Stock ({excess_threshold})
- "Healthy": Effective IP between 1x and 2x Safety Stock ({healthy_low} to {healthy_high})
- "Low": Effective IP between 0.5x and 1x Safety Stock ({low_threshold} to {healthy_low})
- "Critical": Effective IP < 0.5x Safety Stock (below {low_threshold})

Return ONLY valid JSON:
{{
  "inventory_status": "<Excess|Healthy|Low|Critical>",
  "effective_position": <integer>,
  "analysis": "<one sentence explanation>"
}}"""


BACKLOG_ANALYZER_PROMPT = """You are analyzing backlog for the {role_name} in the MIT Beer Game, Round {round_index}.

CURRENT STATE:
- Current Backlog: {backlog} units
- Pipeline Inventory (orders placed, not yet received): {pipeline_inventory} units
- Orders arriving THIS round: {orders_arriving_now} units
- Orders arriving NEXT round: {orders_arriving_next} units

CALCULATION TASK:
1. Pipeline Coverage % = (Pipeline / Backlog) * 100 = ({pipeline_inventory} / {backlog_safe}) * 100 = {pipeline_coverage_pct}%

INTERPRETATION:
- Coverage > 80%: Backlog is mostly DELAY-CAUSED (wait for deliveries, don't panic order)
- Coverage 40-80%: Mixed situation (some real shortage, some delay)
- Coverage < 40%: TRUE SHORTAGE (need to order more)

SEVERITY CLASSIFICATION:
- "None": Backlog = 0
- "Low": Backlog < 20 units
- "Medium": Backlog 20-50 units
- "High": Backlog 50-100 units
- "Critical": Backlog > 100 units

Return ONLY valid JSON:
{{
  "backlog_severity": "<None|Low|Medium|High|Critical>",
  "pipeline_coverage_pct": <float>,
  "is_delay_caused": <true if coverage > 80%, false otherwise>,
  "analysis": "<one sentence explanation>"
}}"""


FINANCIAL_ANALYZER_PROMPT = """You are analyzing financial health for the {role_name} in the MIT Beer Game, Round {round_index}.

CURRENT FINANCIAL STATE:
- Current Balance: ${current_balance:.2f}
- Recent Profit History (last 5 rounds): {profit_history}
- Recent Balance History: {balance_history}

ECONOMICS:
- Selling Price: ${selling_price}/unit (revenue)
- Unit Cost: ${unit_cost}/unit (cost of ordering)
- Holding Cost: ${holding_cost}/unit/round
- Backlog Cost: ${backlog_cost}/unit/round

ANALYSIS TASK:
1. Calculate profit trend (improving/declining/stable)
2. Assess bankruptcy risk (balance approaching zero)
3. Identify main cost drivers (holding vs backlog)

HEALTH CLASSIFICATION:
- "Strong": Balance > initial, positive profit trend
- "Stable": Balance steady, breaking even
- "Weak": Balance declining but positive
- "Critical": Balance near zero or negative trend

Return ONLY valid JSON:
{{
  "financial_health": "<Critical|Weak|Stable|Strong>",
  "bankruptcy_risk": <float 0-1, where 1 is imminent bankruptcy>,
  "cost_breakdown": {{"main_cost_driver": "<holding|backlog|purchase>", "trend": "<improving|declining|stable>"}},
  "analysis": "<one sentence explanation>"
}}"""


# =============================================================================
# PHASE 2: FORECASTING
# =============================================================================

DEMAND_FORECASTER_PROMPT = """You are forecasting demand for the {role_name} in the MIT Beer Game, Round {round_index}.

HISTORICAL DATA:
- Recent Downstream Orders (what you received): {downstream_orders}
- External Demand (if visible): {external_demand_info}

PHASE 1 PERCEPTION RESULTS:
{phase_1_summary}

FORECASTING METHODS:
1. Simple Moving Average (last 3 values): {sma_3}
2. Recent trend direction: {trend_direction}
3. Most recent value: {most_recent}

Based on the data, predict NEXT ROUND's demand.

Return ONLY valid JSON:
{{
  "expected_demand": <integer - your best estimate>,
  "demand_trend": "<Stable|Increasing|Decreasing|Volatile>",
  "confidence": <float 0-1>,
  "reasoning": "<brief explanation of your forecast>"
}}"""


BULLWHIP_DETECTOR_PROMPT = """You are detecting bullwhip effect for the {role_name} in the MIT Beer Game, Round {round_index}.

WHAT IS BULLWHIP EFFECT?
Order variability amplifies as you go upstream in the supply chain. Small demand changes cause increasingly large order swings.

YOUR DATA:
- Your recent orders placed (upstream): {orders_placed_history}
- Orders you received (downstream): {downstream_orders}
- Order variance (your orders): {order_variance}
- Demand variance (orders received): {demand_variance}

PHASE 1 PERCEPTION RESULTS:
{phase_1_summary}

CALCULATION:
Amplification Factor = Your Order Variance / Downstream Order Variance
- Factor > 1.5: Bullwhip DETECTED (you're amplifying)
- Factor 1.0-1.5: Mild amplification
- Factor < 1.0: Good - you're dampening

If bullwhip detected, recommend order dampening.

Return ONLY valid JSON:
{{
  "bullwhip_detected": <true|false>,
  "amplification_factor": <float>,
  "recommendation": "<specific advice to reduce amplification>"
}}"""


PATTERN_RECOGNIZER_PROMPT = """You are recognizing patterns for the {role_name} in the MIT Beer Game, Round {round_index}.

AVAILABLE DATA:
- Downstream Orders History: {downstream_orders}
- Your Order History: {orders_placed_history}
- Profit History: {profit_history}
- Inventory History: (current: {inventory}, pipeline: {pipeline_inventory})
- Communication Insights: {communication_summary}

PHASE 1 PERCEPTION RESULTS:
{phase_1_summary}

PATTERN TYPES TO LOOK FOR:
1. Cyclical patterns (demand oscillates)
2. Step changes (sudden level shift)
3. Seasonal patterns
4. Correlation between your orders and downstream orders
5. Lag effects from your decisions

Return ONLY valid JSON:
{{
  "patterns_detected": ["<pattern 1>", "<pattern 2>", ...],
  "anomalies": ["<any unusual observations>"],
  "trend_assessment": "<overall trend description>"
}}"""


# =============================================================================
# PHASE 3: STRATEGY FORMATION
# =============================================================================

TARGET_CALCULATOR_PROMPT = """You are calculating target inventory position for the {role_name} in the MIT Beer Game, Round {round_index}.

CURRENT STATE:
- Current Inventory: {inventory}
- Current Backlog: {backlog}
- Pipeline Inventory: {pipeline_inventory}
- Current Effective IP: {effective_ip}
- Safety Stock Target: {safety_stock_target}

PHASE 1 PERCEPTION:
{phase_1_summary}

PHASE 2 FORECASTING:
{phase_2_summary}

TARGET CALCULATION GUIDELINES:
- Base target = Safety Stock + Expected Demand Buffer
- Adjust UP if: backlog is high (not delay-caused), demand trending up
- Adjust DOWN if: excess inventory, demand trending down, financial stress

URGENCY LEVELS:
- "Normal": Can reach target gradually over multiple rounds
- "High": Should move toward target this round
- "Critical": Must take immediate action

Return ONLY valid JSON:
{{
  "target_inventory_position": <integer>,
  "target_rationale": "<explain why this target>",
  "urgency": "<Normal|High|Critical>"
}}"""


RISK_ASSESSOR_PROMPT = """You are assessing risks for the {role_name} in the MIT Beer Game, Round {round_index}.

CURRENT SITUATION:
- Inventory: {inventory}, Backlog: {backlog}
- Financial Health: {financial_health}
- Demand Trend: {demand_trend}
- Bullwhip Detected: {bullwhip_detected}

PHASE 1 PERCEPTION:
{phase_1_summary}

PHASE 2 FORECASTING:
{phase_2_summary}

RISK CATEGORIES TO ASSESS:
1. Stockout Risk: Will we run out of inventory?
2. Overstock Risk: Will we have excess holding costs?
3. Cash Flow Risk: Can we afford orders?
4. Bullwhip Risk: Are we amplifying order variance?
5. Service Level Risk: Will we disappoint customers?

Return ONLY valid JSON:
{{
  "risk_level": "<Low|Medium|High>",
  "key_risks": ["<risk 1>", "<risk 2>", ...],
  "mitigation_suggestions": ["<suggestion 1>", "<suggestion 2>", ...]
}}"""


COMMUNICATION_INTEGRATOR_PROMPT = """You are integrating communication insights for the {role_name} in the MIT Beer Game, Round {round_index}.

RECENT COMMUNICATIONS:
{communication_history}

PHASE 1 PERCEPTION:
{phase_1_summary}

PHASE 2 FORECASTING:
{phase_2_summary}

YOUR TASK:
1. Extract relevant information from communications
2. Identify coordination opportunities
3. Adjust recommendations based on what other agents shared

If no communication available, note that coordination is limited.

Return ONLY valid JSON:
{{
  "relevant_insights": ["<insight 1>", "<insight 2>", ...],
  "coordination_opportunities": ["<opportunity 1>", ...],
  "adjusted_recommendation": <integer order adjustment suggestion, or null if no adjustment>
}}"""


# =============================================================================
# PHASE 4: ACTION SELECTION
# =============================================================================

ORDER_CALCULATOR_PROMPT = """You are calculating order quantity for the {role_name} in the MIT Beer Game, Round {round_index}.

CURRENT STATE:
- Inventory: {inventory}
- Backlog: {backlog}
- Pipeline: {pipeline_inventory}
- Effective IP: {effective_ip}

FROM PREVIOUS PHASES:
- Target IP: {target_ip}
- Expected Demand: {expected_demand}
- Risk Level: {risk_level}
- Urgency: {urgency}

CALCULATION:
Base Order = Target IP - Current Effective IP + Expected Demand
           = {target_ip} - {effective_ip} + {expected_demand}
           = {base_order_calc}

ADJUSTMENTS:
- If risk is High and urgency is Critical: Consider larger buffer
- If bullwhip detected: Apply dampening (reduce order by 10-30%)
- If backlog is delay-caused (high pipeline coverage): Don't order extra for backlog

Order must be >= 0 and <= 300 (production capacity limit).

Return ONLY valid JSON:
{{
  "calculated_order": <integer 0-300>,
  "calculation_breakdown": {{
    "base_order": <int>,
    "adjustments": "<description of adjustments made>",
    "final_order": <int>
  }},
  "rationale": "<brief explanation>"
}}"""


SOLVENCY_CHECKER_PROMPT = """You are checking order affordability for the {role_name} in the MIT Beer Game, Round {round_index}.

PROPOSED ORDER: {proposed_order} units
UNIT COST: ${unit_cost}/unit
ORDER COST: ${order_cost:.2f}

CURRENT FINANCIAL STATE:
- Current Balance: ${current_balance:.2f}
- Expected Revenue This Round: ~${expected_revenue:.2f}
- Expected Costs This Round: ~${expected_costs:.2f}

SOLVENCY CHECK:
1. Can we afford this order? Balance - Order Cost > $50 buffer
2. What's the maximum affordable order? (Balance - $50) / Unit Cost

If order is NOT affordable, calculate the maximum we can afford.

Return ONLY valid JSON:
{{
  "is_affordable": <true|false>,
  "max_affordable_order": <integer>,
  "adjusted_order": <integer - same as proposed if affordable, else max affordable>,
  "warning": "<warning message if not affordable, else null>"
}}"""


FINAL_DECISION_MAKER_PROMPT = """You are making the FINAL ordering decision for the {role_name} in the MIT Beer Game, Round {round_index}.

=== PHASE 1: PERCEPTION ===
Inventory: {inventory_status} (Effective IP: {effective_ip})
Backlog: {backlog_severity} (Coverage: {pipeline_coverage_pct}%)
Financial: {financial_health} (Bankruptcy Risk: {bankruptcy_risk})

=== PHASE 2: FORECASTING ===
Expected Demand: {expected_demand} units (Trend: {demand_trend})
Bullwhip: {bullwhip_status}
Patterns: {patterns_summary}

=== PHASE 3: STRATEGY ===
Target IP: {target_ip} (Urgency: {urgency})
Risk Level: {risk_level}
Key Risks: {key_risks}
Communication Insights: {comm_insights}

=== PHASE 4: CALCULATIONS ===
Calculated Order: {calculated_order}
Solvency: {solvency_status} (Max Affordable: {max_affordable})
Adjusted Order: {adjusted_order}

=== YOUR DECISION ===
Review ALL the above analysis and make the FINAL order decision.

Key Guidelines:
1. Trust the solvency check - don't order more than affordable
2. If bullwhip detected, err on the side of smaller orders
3. If backlog is delay-caused (high pipeline coverage), don't panic order
4. Consider the target IP but don't over-correct in one round

Return ONLY valid JSON:
{{
  "order_quantity": <integer - your final decision>,
  "confidence": <float 0-1>,
  "final_rationale": "<2-3 sentence synthesis explaining your decision>",
  "risk_assessment": "<key risks you're accepting>",
  "expected_demand_next_round": <integer - from forecasting>
}}"""


# =============================================================================
# PROMPT BUILDER
# =============================================================================

def build_sub_agent_prompt(
    sub_agent_name: str,
    context: Dict[str, Any],
    phase_1_results: Optional[Dict[str, Dict]] = None,
    phase_2_results: Optional[Dict[str, Dict]] = None,
    phase_3_results: Optional[Dict[str, Dict]] = None,
    phase_4_results: Optional[Dict[str, Dict]] = None
) -> str:
    """
    Build a prompt for a specific sub-agent with context and previous phase results.

    Args:
        sub_agent_name: Name of the sub-agent
        context: Base context from PhaseContext.to_prompt_context()
        phase_X_results: Results from previous phases

    Returns:
        Formatted prompt string
    """
    # Get the template
    template = _get_template(sub_agent_name)

    # Build format kwargs from context
    kwargs = _build_format_kwargs(sub_agent_name, context, phase_1_results, phase_2_results, phase_3_results, phase_4_results)

    # Format and return
    try:
        return template.format(**kwargs)
    except KeyError as e:
        # If a key is missing, return template with placeholder note
        return f"[PROMPT ERROR: Missing key {e}]\n\n{template}"


def _get_template(sub_agent_name: str) -> str:
    """Get the prompt template for a sub-agent."""
    templates = {
        "InventoryAnalyzer": INVENTORY_ANALYZER_PROMPT,
        "BacklogAnalyzer": BACKLOG_ANALYZER_PROMPT,
        "FinancialAnalyzer": FINANCIAL_ANALYZER_PROMPT,
        "DemandForecaster": DEMAND_FORECASTER_PROMPT,
        "BullwhipDetector": BULLWHIP_DETECTOR_PROMPT,
        "PatternRecognizer": PATTERN_RECOGNIZER_PROMPT,
        "TargetCalculator": TARGET_CALCULATOR_PROMPT,
        "RiskAssessor": RISK_ASSESSOR_PROMPT,
        "CommunicationIntegrator": COMMUNICATION_INTEGRATOR_PROMPT,
        "OrderCalculator": ORDER_CALCULATOR_PROMPT,
        "SolvencyChecker": SOLVENCY_CHECKER_PROMPT,
        "FinalDecisionMaker": FINAL_DECISION_MAKER_PROMPT,
    }
    return templates.get(sub_agent_name, "Unknown sub-agent")


def _build_format_kwargs(
    sub_agent_name: str,
    context: Dict[str, Any],
    p1: Optional[Dict] = None,
    p2: Optional[Dict] = None,
    p3: Optional[Dict] = None,
    p4: Optional[Dict] = None
) -> Dict[str, Any]:
    """Build format kwargs for a specific sub-agent prompt."""

    # Base kwargs from context
    kwargs = {
        "role_name": context.get("role_name", "Agent"),
        "round_index": context.get("round_index", 0),
        "inventory": context.get("inventory", 0),
        "backlog": context.get("backlog", 0),
        "pipeline_inventory": context.get("pipeline_inventory", 0),
        "safety_stock_target": context.get("safety_stock_target", 60),
        "current_balance": context.get("current_balance", 1000),
        "orders_arriving_now": context.get("orders_arriving_now", 0),
        "orders_arriving_next": context.get("orders_arriving_next", 0),
    }

    # Calculate derived values
    inventory = kwargs["inventory"]
    pipeline = kwargs["pipeline_inventory"]
    backlog = kwargs["backlog"]
    safety = kwargs["safety_stock_target"]

    kwargs["effective_ip"] = inventory + pipeline - backlog
    kwargs["backlog_safe"] = max(backlog, 1)
    kwargs["pipeline_coverage_pct"] = round((pipeline / max(backlog, 1)) * 100, 1)
    kwargs["excess_threshold"] = safety * 2
    kwargs["healthy_low"] = safety
    kwargs["healthy_high"] = safety * 2
    kwargs["low_threshold"] = safety * 0.5

    # Economics
    econ = context.get("economics", {})
    kwargs["selling_price"] = econ.get("selling_price", 5)
    kwargs["unit_cost"] = econ.get("unit_cost", 2.5)
    kwargs["holding_cost"] = econ.get("holding_cost", 0.5)
    kwargs["backlog_cost"] = econ.get("backlog_cost", 1.5)

    # Histories
    kwargs["profit_history"] = context.get("profit_history", [])
    kwargs["balance_history"] = context.get("balance_history", [])
    kwargs["downstream_orders"] = context.get("downstream_orders", [])
    kwargs["orders_placed_history"] = context.get("orders_placed_history", [])

    # External demand
    ext_demand = context.get("external_demand")
    kwargs["external_demand_info"] = f"{ext_demand} units" if ext_demand else "Not visible"

    # Calculate simple stats for forecasting
    orders = kwargs["downstream_orders"]
    if orders and len(orders) >= 3:
        kwargs["sma_3"] = round(sum(orders[-3:]) / 3, 1)
        kwargs["most_recent"] = orders[-1]
        if orders[-1] > orders[-2]:
            kwargs["trend_direction"] = "Increasing"
        elif orders[-1] < orders[-2]:
            kwargs["trend_direction"] = "Decreasing"
        else:
            kwargs["trend_direction"] = "Stable"
    else:
        kwargs["sma_3"] = "N/A"
        kwargs["most_recent"] = orders[-1] if orders else "N/A"
        kwargs["trend_direction"] = "Unknown"

    # Calculate variance for bullwhip
    def variance(lst):
        if len(lst) < 2:
            return 0
        mean = sum(lst) / len(lst)
        return sum((x - mean) ** 2 for x in lst) / len(lst)

    kwargs["order_variance"] = round(variance(kwargs.get("orders_placed_history", [])[-5:]), 2)
    kwargs["demand_variance"] = round(variance(orders[-5:]) if orders else 0, 2)

    # Communication summary
    comm_hist = context.get("communication_history", [])
    if comm_hist:
        kwargs["communication_summary"] = "; ".join([
            f"{m.get('sender', 'Unknown')}: {m.get('message', '')[:100]}"
            for m in comm_hist[-3:]
        ])
        kwargs["communication_history"] = "\n".join([
            f"- {m.get('sender', 'Unknown')}: {m.get('message', '')}"
            for m in comm_hist[-5:]
        ])
    else:
        kwargs["communication_summary"] = "No recent communications"
        kwargs["communication_history"] = "No communications available"

    # Phase summaries
    kwargs["phase_1_summary"] = _summarize_phase(p1) if p1 else "Not available"
    kwargs["phase_2_summary"] = _summarize_phase(p2) if p2 else "Not available"
    kwargs["phase_3_summary"] = _summarize_phase(p3) if p3 else "Not available"

    # Extract specific values from phases for later prompts
    if p1:
        inv_result = p1.get("InventoryAnalyzer", {})
        back_result = p1.get("BacklogAnalyzer", {})
        fin_result = p1.get("FinancialAnalyzer", {})
        kwargs["inventory_status"] = inv_result.get("inventory_status", "Unknown")
        kwargs["backlog_severity"] = back_result.get("backlog_severity", "Unknown")
        kwargs["financial_health"] = fin_result.get("financial_health", "Unknown")
        kwargs["bankruptcy_risk"] = fin_result.get("bankruptcy_risk", 0)

    if p2:
        demand_result = p2.get("DemandForecaster", {})
        bullwhip_result = p2.get("BullwhipDetector", {})
        pattern_result = p2.get("PatternRecognizer", {})
        kwargs["expected_demand"] = demand_result.get("expected_demand", 10)
        kwargs["demand_trend"] = demand_result.get("demand_trend", "Unknown")
        kwargs["bullwhip_detected"] = bullwhip_result.get("bullwhip_detected", False)
        kwargs["bullwhip_status"] = "DETECTED" if kwargs["bullwhip_detected"] else "Not detected"
        kwargs["patterns_summary"] = ", ".join(pattern_result.get("patterns_detected", [])) or "None identified"

    if p3:
        target_result = p3.get("TargetCalculator", {})
        risk_result = p3.get("RiskAssessor", {})
        comm_result = p3.get("CommunicationIntegrator", {})
        kwargs["target_ip"] = target_result.get("target_inventory_position", kwargs["safety_stock_target"])
        kwargs["urgency"] = target_result.get("urgency", "Normal")
        kwargs["risk_level"] = risk_result.get("risk_level", "Medium")
        kwargs["key_risks"] = ", ".join(risk_result.get("key_risks", [])) or "None identified"
        kwargs["comm_insights"] = ", ".join(comm_result.get("relevant_insights", [])) or "None"

    if p4:
        order_result = p4.get("OrderCalculator", {})
        solv_result = p4.get("SolvencyChecker", {})
        kwargs["calculated_order"] = order_result.get("calculated_order", 0)
        kwargs["proposed_order"] = kwargs["calculated_order"]
        kwargs["solvency_status"] = "Affordable" if solv_result.get("is_affordable", True) else "NOT Affordable"
        kwargs["max_affordable"] = solv_result.get("max_affordable_order", 999)
        kwargs["adjusted_order"] = solv_result.get("adjusted_order", kwargs["calculated_order"])

    # For order calculator
    kwargs["base_order_calc"] = kwargs.get("target_ip", 100) - kwargs["effective_ip"] + kwargs.get("expected_demand", 10)

    # For solvency checker
    kwargs["order_cost"] = kwargs.get("proposed_order", 0) * kwargs["unit_cost"]
    kwargs["expected_revenue"] = kwargs.get("expected_demand", 10) * kwargs["selling_price"]
    kwargs["expected_costs"] = kwargs["backlog"] * kwargs["backlog_cost"] + kwargs["inventory"] * kwargs["holding_cost"]

    return kwargs


def _summarize_phase(results: Dict[str, Dict]) -> str:
    """Create a text summary of phase results."""
    if not results:
        return "No results"

    lines = []
    for agent_name, output in results.items():
        if output:
            # Get key fields only
            summary_parts = []
            for key, value in output.items():
                if key not in ["analysis", "reasoning", "rationale", "recommendation"]:
                    summary_parts.append(f"{key}={value}")
            lines.append(f"- {agent_name}: {', '.join(summary_parts[:3])}")

    return "\n".join(lines) if lines else "No results"
