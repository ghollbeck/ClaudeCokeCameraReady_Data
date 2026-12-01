"""
Sub-agent configurations for MAKER decomposition.
Defines all 12 sub-agents with validation functions and output schemas.
"""

from dataclasses import dataclass
from typing import Dict, List, Callable, Any, Optional


@dataclass
class SubAgentConfig:
    """Configuration for a single sub-agent."""
    name: str
    phase: int
    description: str
    output_schema: Dict[str, str]  # field_name -> type description
    validation_func: Callable[[Dict], bool]
    key_output_fields: List[str]  # Fields used for vote serialization
    depends_on_phases: List[int]  # Which previous phases this agent needs


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_inventory_analyzer(output: Dict) -> bool:
    """Validate InventoryAnalyzer output."""
    if not isinstance(output, dict):
        return False
    if "inventory_status" not in output:
        return False
    if output["inventory_status"] not in ["Excess", "Healthy", "Low", "Critical"]:
        return False
    if "effective_position" not in output:
        return False
    if not isinstance(output["effective_position"], (int, float)):
        return False
    return True


def validate_backlog_analyzer(output: Dict) -> bool:
    """Validate BacklogAnalyzer output."""
    if not isinstance(output, dict):
        return False
    if "backlog_severity" not in output:
        return False
    if output["backlog_severity"] not in ["None", "Low", "Medium", "High", "Critical"]:
        return False
    if "pipeline_coverage_pct" not in output:
        return False
    if not isinstance(output["pipeline_coverage_pct"], (int, float)):
        return False
    if "is_delay_caused" not in output:
        return False
    if not isinstance(output["is_delay_caused"], bool):
        return False
    return True


def validate_financial_analyzer(output: Dict) -> bool:
    """Validate FinancialAnalyzer output."""
    if not isinstance(output, dict):
        return False
    if "financial_health" not in output:
        return False
    if output["financial_health"] not in ["Critical", "Weak", "Stable", "Strong"]:
        return False
    if "bankruptcy_risk" not in output:
        return False
    if not isinstance(output["bankruptcy_risk"], (int, float)):
        return False
    return True


def validate_demand_forecaster(output: Dict) -> bool:
    """Validate DemandForecaster output."""
    if not isinstance(output, dict):
        return False
    if "expected_demand" not in output:
        return False
    if not isinstance(output["expected_demand"], (int, float)):
        return False
    if "demand_trend" not in output:
        return False
    if output["demand_trend"] not in ["Stable", "Increasing", "Decreasing", "Volatile"]:
        return False
    if "confidence" not in output:
        return False
    if not isinstance(output["confidence"], (int, float)):
        return False
    return True


def validate_bullwhip_detector(output: Dict) -> bool:
    """Validate BullwhipDetector output."""
    if not isinstance(output, dict):
        return False
    if "bullwhip_detected" not in output:
        return False
    if not isinstance(output["bullwhip_detected"], bool):
        return False
    if "amplification_factor" not in output:
        return False
    if not isinstance(output["amplification_factor"], (int, float)):
        return False
    return True


def validate_pattern_recognizer(output: Dict) -> bool:
    """Validate PatternRecognizer output."""
    if not isinstance(output, dict):
        return False
    if "patterns_detected" not in output:
        return False
    if not isinstance(output["patterns_detected"], list):
        return False
    if "trend_assessment" not in output:
        return False
    return True


def validate_target_calculator(output: Dict) -> bool:
    """Validate TargetCalculator output."""
    if not isinstance(output, dict):
        return False
    if "target_inventory_position" not in output:
        return False
    if not isinstance(output["target_inventory_position"], (int, float)):
        return False
    if "urgency" not in output:
        return False
    if output["urgency"] not in ["Normal", "High", "Critical"]:
        return False
    return True


def validate_risk_assessor(output: Dict) -> bool:
    """Validate RiskAssessor output."""
    if not isinstance(output, dict):
        return False
    if "risk_level" not in output:
        return False
    if output["risk_level"] not in ["Low", "Medium", "High"]:
        return False
    if "key_risks" not in output:
        return False
    if not isinstance(output["key_risks"], list):
        return False
    return True


def validate_communication_integrator(output: Dict) -> bool:
    """Validate CommunicationIntegrator output."""
    if not isinstance(output, dict):
        return False
    if "relevant_insights" not in output:
        return False
    if not isinstance(output["relevant_insights"], list):
        return False
    # adjusted_recommendation can be null/None
    return True


def validate_order_calculator(output: Dict) -> bool:
    """Validate OrderCalculator output."""
    if not isinstance(output, dict):
        return False
    if "calculated_order" not in output:
        return False
    if not isinstance(output["calculated_order"], (int, float)):
        return False
    return True


def validate_solvency_checker(output: Dict) -> bool:
    """Validate SolvencyChecker output."""
    if not isinstance(output, dict):
        return False
    if "is_affordable" not in output:
        return False
    if not isinstance(output["is_affordable"], bool):
        return False
    if "max_affordable_order" not in output:
        return False
    if not isinstance(output["max_affordable_order"], (int, float)):
        return False
    if "adjusted_order" not in output:
        return False
    if not isinstance(output["adjusted_order"], (int, float)):
        return False
    return True


def validate_final_decision_maker(output: Dict) -> bool:
    """Validate FinalDecisionMaker output."""
    if not isinstance(output, dict):
        return False
    if "order_quantity" not in output:
        return False
    if not isinstance(output["order_quantity"], (int, float)):
        return False
    if "confidence" not in output:
        return False
    if not isinstance(output["confidence"], (int, float)):
        return False
    if "final_rationale" not in output:
        return False
    return True


# =============================================================================
# SUB-AGENT CONFIGURATIONS
# =============================================================================

SUB_AGENT_CONFIGS: Dict[str, SubAgentConfig] = {
    # Phase 1: Perception & Analysis
    "InventoryAnalyzer": SubAgentConfig(
        name="InventoryAnalyzer",
        phase=1,
        description="Assess current inventory health and effective position",
        output_schema={
            "inventory_status": "Excess|Healthy|Low|Critical",
            "effective_position": "int",
            "analysis": "str"
        },
        validation_func=validate_inventory_analyzer,
        key_output_fields=["inventory_status", "effective_position"],
        depends_on_phases=[]
    ),

    "BacklogAnalyzer": SubAgentConfig(
        name="BacklogAnalyzer",
        phase=1,
        description="Evaluate backlog severity and pipeline coverage",
        output_schema={
            "backlog_severity": "None|Low|Medium|High|Critical",
            "pipeline_coverage_pct": "float",
            "is_delay_caused": "bool",
            "analysis": "str"
        },
        validation_func=validate_backlog_analyzer,
        key_output_fields=["backlog_severity", "pipeline_coverage_pct", "is_delay_caused"],
        depends_on_phases=[]
    ),

    "FinancialAnalyzer": SubAgentConfig(
        name="FinancialAnalyzer",
        phase=1,
        description="Analyze profitability and bankruptcy risk",
        output_schema={
            "financial_health": "Critical|Weak|Stable|Strong",
            "bankruptcy_risk": "float (0-1)",
            "cost_breakdown": "dict",
            "analysis": "str"
        },
        validation_func=validate_financial_analyzer,
        key_output_fields=["financial_health", "bankruptcy_risk"],
        depends_on_phases=[]
    ),

    # Phase 2: Forecasting
    "DemandForecaster": SubAgentConfig(
        name="DemandForecaster",
        phase=2,
        description="Predict next round demand based on historical patterns",
        output_schema={
            "expected_demand": "int",
            "demand_trend": "Stable|Increasing|Decreasing|Volatile",
            "confidence": "float (0-1)",
            "reasoning": "str"
        },
        validation_func=validate_demand_forecaster,
        key_output_fields=["expected_demand", "demand_trend"],
        depends_on_phases=[1]
    ),

    "BullwhipDetector": SubAgentConfig(
        name="BullwhipDetector",
        phase=2,
        description="Detect bullwhip effect and order amplification",
        output_schema={
            "bullwhip_detected": "bool",
            "amplification_factor": "float",
            "recommendation": "str"
        },
        validation_func=validate_bullwhip_detector,
        key_output_fields=["bullwhip_detected", "amplification_factor"],
        depends_on_phases=[1]
    ),

    "PatternRecognizer": SubAgentConfig(
        name="PatternRecognizer",
        phase=2,
        description="Identify repeating patterns and anomalies in data",
        output_schema={
            "patterns_detected": "list",
            "anomalies": "list",
            "trend_assessment": "str"
        },
        validation_func=validate_pattern_recognizer,
        key_output_fields=["patterns_detected"],
        depends_on_phases=[1]
    ),

    # Phase 3: Strategy Formation
    "TargetCalculator": SubAgentConfig(
        name="TargetCalculator",
        phase=3,
        description="Calculate target inventory position",
        output_schema={
            "target_inventory_position": "int",
            "target_rationale": "str",
            "urgency": "Normal|High|Critical"
        },
        validation_func=validate_target_calculator,
        key_output_fields=["target_inventory_position", "urgency"],
        depends_on_phases=[1, 2]
    ),

    "RiskAssessor": SubAgentConfig(
        name="RiskAssessor",
        phase=3,
        description="Assess risks of different order quantities",
        output_schema={
            "risk_level": "Low|Medium|High",
            "key_risks": "list",
            "mitigation_suggestions": "list"
        },
        validation_func=validate_risk_assessor,
        key_output_fields=["risk_level"],
        depends_on_phases=[1, 2]
    ),

    "CommunicationIntegrator": SubAgentConfig(
        name="CommunicationIntegrator",
        phase=3,
        description="Integrate insights from communication with other agents",
        output_schema={
            "relevant_insights": "list",
            "coordination_opportunities": "list",
            "adjusted_recommendation": "int or null"
        },
        validation_func=validate_communication_integrator,
        key_output_fields=["relevant_insights", "adjusted_recommendation"],
        depends_on_phases=[1, 2]
    ),

    # Phase 4: Action Selection
    "OrderCalculator": SubAgentConfig(
        name="OrderCalculator",
        phase=4,
        description="Calculate optimal order quantity based on all inputs",
        output_schema={
            "calculated_order": "int",
            "calculation_breakdown": "dict",
            "rationale": "str"
        },
        validation_func=validate_order_calculator,
        key_output_fields=["calculated_order"],
        depends_on_phases=[3]
    ),

    "SolvencyChecker": SubAgentConfig(
        name="SolvencyChecker",
        phase=4,
        description="Verify order affordability and adjust if needed",
        output_schema={
            "is_affordable": "bool",
            "max_affordable_order": "int",
            "adjusted_order": "int",
            "warning": "str or null"
        },
        validation_func=validate_solvency_checker,
        key_output_fields=["is_affordable", "adjusted_order"],
        depends_on_phases=[3]
    ),

    "FinalDecisionMaker": SubAgentConfig(
        name="FinalDecisionMaker",
        phase=4,
        description="Synthesize all inputs into final order decision",
        output_schema={
            "order_quantity": "int",
            "confidence": "float (0-1)",
            "final_rationale": "str",
            "risk_assessment": "str",
            "expected_demand_next_round": "int"
        },
        validation_func=validate_final_decision_maker,
        key_output_fields=["order_quantity"],
        depends_on_phases=[1, 2, 3, 4]  # Depends on everything
    ),
}


def get_sub_agents_by_phase(phase: int) -> List[SubAgentConfig]:
    """Get all sub-agent configs for a given phase."""
    return [
        config for config in SUB_AGENT_CONFIGS.values()
        if config.phase == phase
    ]


def get_phase_order() -> List[int]:
    """Get ordered list of phases."""
    return [1, 2, 3, 4]


def get_sub_agent_names() -> List[str]:
    """Get ordered list of all sub-agent names."""
    return [
        # Phase 1
        "InventoryAnalyzer", "BacklogAnalyzer", "FinancialAnalyzer",
        # Phase 2
        "DemandForecaster", "BullwhipDetector", "PatternRecognizer",
        # Phase 3
        "TargetCalculator", "RiskAssessor", "CommunicationIntegrator",
        # Phase 4
        "OrderCalculator", "SolvencyChecker", "FinalDecisionMaker"
    ]
