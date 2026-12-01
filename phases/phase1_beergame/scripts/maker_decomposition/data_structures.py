"""
Data structures for MAKER-style decomposition.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from datetime import datetime


@dataclass
class SubAgentResult:
    """Result from a single sub-agent execution."""
    sub_agent_name: str
    phase: int
    raw_response: str
    parsed_output: Optional[Dict[str, Any]]
    is_valid: bool
    error_type: Optional[str]  # "json_parse", "validation", "timeout", None
    vote_count: int
    total_votes: int
    inference_time: float
    token_usage: Dict[str, int]
    cost_usd: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SubAgentMetrics:
    """Metrics for a single sub-agent execution."""
    sub_agent_name: str
    phase: int
    round_index: int
    agent_role: str

    # Call metrics
    total_attempts: int
    valid_votes: int
    winning_vote_count: int

    # Errors
    json_parse_errors: int
    validation_errors: int
    timeout_errors: int

    # Cost
    total_tokens: int
    total_cost_usd: float
    inference_time_seconds: float

    # Timestamp
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PhaseContext:
    """Context accumulated through phases for MAKER decomposition."""

    # Base context (always available)
    agent_role: str
    round_index: int
    inventory: int
    backlog: int
    current_balance: float
    pipeline_inventory: int
    downstream_orders_history: List[int]
    profit_history: List[float]
    balance_history: List[float]
    shipments_in_transit: Dict[int, int]
    orders_in_transit: Dict[int, int]

    # Economics
    selling_price: float
    unit_cost: float
    holding_cost: float
    backlog_cost: float
    safety_stock_target: float = 60.0

    # Optional context
    communication_history: Optional[List[Dict]] = None
    memory_context: Optional[str] = None
    orchestrator_advice: Optional[str] = None
    external_demand_visible: bool = False
    current_external_demand: Optional[int] = None
    external_demand_history: Optional[List[int]] = None

    # Phase results (accumulated during execution)
    phase_1_results: Optional[Dict[str, Dict]] = None
    phase_2_results: Optional[Dict[str, Dict]] = None
    phase_3_results: Optional[Dict[str, Dict]] = None
    phase_4_results: Optional[Dict[str, Dict]] = None

    def to_prompt_context(self, include_phases: Optional[List[int]] = None) -> Dict[str, Any]:
        """Convert to dict for prompt templating."""
        ctx = {
            "role_name": self.agent_role,
            "round_index": self.round_index,
            "inventory": self.inventory,
            "backlog": self.backlog,
            "current_balance": self.current_balance,
            "pipeline_inventory": self.pipeline_inventory,
            "downstream_orders": self.downstream_orders_history[-10:] if self.downstream_orders_history else [],
            "profit_history": self.profit_history[-5:] if self.profit_history else [],
            "balance_history": self.balance_history[-5:] if self.balance_history else [],
            "safety_stock_target": self.safety_stock_target,
            "orders_arriving_now": self.orders_in_transit.get(0, 0) if self.orders_in_transit else 0,
            "orders_arriving_next": self.orders_in_transit.get(1, 0) if self.orders_in_transit else 0,
            "economics": {
                "selling_price": self.selling_price,
                "unit_cost": self.unit_cost,
                "holding_cost": self.holding_cost,
                "backlog_cost": self.backlog_cost
            }
        }

        # Add communication context if available
        if self.communication_history:
            ctx["communication_history"] = self.communication_history[-5:]

        # Add memory context if available
        if self.memory_context:
            ctx["memory_context"] = self.memory_context

        # Add external demand if visible
        if self.external_demand_visible and self.current_external_demand is not None:
            ctx["external_demand"] = self.current_external_demand
            ctx["external_demand_history"] = self.external_demand_history[-5:] if self.external_demand_history else []

        # Add phase results if requested
        if include_phases:
            if 1 in include_phases and self.phase_1_results:
                ctx["phase_1"] = self.phase_1_results
            if 2 in include_phases and self.phase_2_results:
                ctx["phase_2"] = self.phase_2_results
            if 3 in include_phases and self.phase_3_results:
                ctx["phase_3"] = self.phase_3_results
            if 4 in include_phases and self.phase_4_results:
                ctx["phase_4"] = self.phase_4_results

        return ctx

    def get_effective_inventory_position(self) -> int:
        """Calculate effective inventory position."""
        return self.inventory + self.pipeline_inventory - self.backlog

    def get_pipeline_coverage(self) -> float:
        """Calculate pipeline coverage percentage."""
        if self.backlog <= 0:
            return 1.0
        return self.pipeline_inventory / self.backlog


@dataclass
class MAKERDecisionOutput:
    """Complete output from MAKER decomposition."""

    # Final decision
    order_quantity: int
    confidence: float
    rationale: str
    risk_assessment: str
    expected_demand_next_round: int

    # Sub-agent breakdown
    sub_agent_results: Dict[str, SubAgentResult]

    # Aggregated metrics
    total_llm_calls: int
    total_cost_usd: float
    total_inference_time: float

    # Error summary
    error_summary: Dict[str, Dict[str, int]]  # sub_agent -> error_counts

    # Phase summaries
    phase_summaries: Dict[int, Dict[str, Any]]

    def to_standard_decision_dict(self, role_name: str, inventory: int, backlog: int) -> Dict[str, Any]:
        """Convert to standard DecisionOutput format for pipeline compatibility."""
        return {
            "role_name": role_name,
            "inventory": inventory,
            "backlog": backlog,
            "order_quantity": self.order_quantity,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "risk_assessment": self.risk_assessment,
            "expected_demand_next_round": self.expected_demand_next_round,
            "calc": {
                "maker_decomposition": True,
                "total_llm_calls": self.total_llm_calls,
                "total_cost_usd": self.total_cost_usd,
                "phases": self.phase_summaries,
                "sub_agents": {
                    name: result.parsed_output
                    for name, result in self.sub_agent_results.items()
                    if result.is_valid and result.parsed_output
                },
                "error_summary": self.error_summary
            }
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_quantity": self.order_quantity,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "risk_assessment": self.risk_assessment,
            "expected_demand_next_round": self.expected_demand_next_round,
            "total_llm_calls": self.total_llm_calls,
            "total_cost_usd": self.total_cost_usd,
            "total_inference_time": self.total_inference_time,
            "error_summary": self.error_summary,
            "phase_summaries": self.phase_summaries,
            "sub_agent_results": {
                name: result.to_dict()
                for name, result in self.sub_agent_results.items()
            }
        }
