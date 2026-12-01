"""
Logging infrastructure for MAKER decomposition.
Tracks all sub-agent calls, errors, and costs.
"""

import json
import os
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Dict, List, Optional, Any


@dataclass
class MAKERCallRecord:
    """Record of a single MAKER sub-agent LLM call."""
    timestamp: str
    sub_agent_name: str
    phase: int
    agent_role: str
    round_index: int

    # Call details
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    inference_time_seconds: float
    cost_usd: float

    # Voting details
    vote_number: int
    total_votes_for_subagent: int
    is_winning_vote: bool

    # Error tracking
    is_valid: bool
    error_type: Optional[str]  # "json_parse", "validation", "timeout", None

    # Response info
    response_preview: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MAKERLogger:
    """
    Comprehensive logger for MAKER decomposition system.
    Tracks all sub-agent calls, errors, costs, and generates summaries.
    """

    def __init__(self, results_folder: Optional[str] = None):
        """
        Initialize MAKER logger.

        Args:
            results_folder: Path to save log files (optional)
        """
        self.results_folder = results_folder

        # In-memory metrics
        self.call_records: List[MAKERCallRecord] = []

        # Per-round tracking
        self.round_summaries: Dict[int, Dict[str, Any]] = {}

        # Aggregated error counts
        self.error_counts_by_subagent: Dict[str, Dict[str, int]] = {}
        self.error_counts_by_phase: Dict[int, Dict[str, int]] = {}

        # Cost tracking
        self.total_cost: float = 0.0
        self.total_tokens: int = 0
        self.total_calls: int = 0

    def log_sub_agent_call(
        self,
        sub_agent_name: str,
        phase: int,
        agent_role: str,
        round_index: int,
        prompt_tokens: int,
        completion_tokens: int,
        inference_time: float,
        cost: float,
        vote_number: int,
        total_votes: int,
        is_winning: bool,
        is_valid: bool,
        error_type: Optional[str],
        response_preview: str
    ):
        """Log a single sub-agent LLM call."""

        record = MAKERCallRecord(
            timestamp=datetime.now().isoformat(),
            sub_agent_name=sub_agent_name,
            phase=phase,
            agent_role=agent_role,
            round_index=round_index,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            inference_time_seconds=inference_time,
            cost_usd=cost,
            vote_number=vote_number,
            total_votes_for_subagent=total_votes,
            is_winning_vote=is_winning,
            is_valid=is_valid,
            error_type=error_type,
            response_preview=response_preview[:200] if response_preview else ""
        )

        self.call_records.append(record)
        self.total_calls += 1
        self.total_cost += cost
        self.total_tokens += prompt_tokens + completion_tokens

        # Update error counts
        if error_type:
            self._update_error_counts(sub_agent_name, phase, error_type)

    def _update_error_counts(self, sub_agent_name: str, phase: int, error_type: str):
        """Update error tracking dictionaries."""
        # By sub-agent
        if sub_agent_name not in self.error_counts_by_subagent:
            self.error_counts_by_subagent[sub_agent_name] = {
                "json_parse": 0,
                "validation": 0,
                "timeout": 0,
                "total": 0
            }
        self.error_counts_by_subagent[sub_agent_name][error_type] += 1
        self.error_counts_by_subagent[sub_agent_name]["total"] += 1

        # By phase
        if phase not in self.error_counts_by_phase:
            self.error_counts_by_phase[phase] = {
                "json_parse": 0,
                "validation": 0,
                "timeout": 0,
                "total": 0
            }
        self.error_counts_by_phase[phase][error_type] += 1
        self.error_counts_by_phase[phase]["total"] += 1

    def log_phase_complete(
        self,
        phase: int,
        agent_role: str,
        round_index: int,
        results: Dict[str, Any],
        phase_cost: float,
        phase_time: float
    ):
        """Log completion of a phase."""
        key = f"round_{round_index}_{agent_role}_phase_{phase}"

        phase_summary = {
            "phase": phase,
            "agent_role": agent_role,
            "round_index": round_index,
            "sub_agents_run": list(results.keys()),
            "successful": sum(1 for r in results.values() if r is not None),
            "failed": sum(1 for r in results.values() if r is None),
            "total_cost": phase_cost,
            "total_time": phase_time,
            "timestamp": datetime.now().isoformat()
        }

        self.round_summaries[key] = phase_summary

    def log_decision_complete(
        self,
        agent_role: str,
        round_index: int,
        final_order: int,
        total_cost: float,
        total_time: float,
        total_calls: int,
        error_summary: Dict[str, Dict[str, int]]
    ):
        """Log completion of a full decision (all 12 sub-agents)."""
        key = f"round_{round_index}_{agent_role}_decision"

        decision_summary = {
            "agent_role": agent_role,
            "round_index": round_index,
            "final_order": final_order,
            "total_cost": total_cost,
            "total_time": total_time,
            "total_calls": total_calls,
            "error_summary": error_summary,
            "timestamp": datetime.now().isoformat()
        }

        self.round_summaries[key] = decision_summary

    def get_error_summary(self) -> Dict[str, Any]:
        """Get comprehensive error summary."""
        return {
            "by_subagent": self.error_counts_by_subagent,
            "by_phase": self.error_counts_by_phase,
            "totals": {
                "json_parse": sum(
                    counts.get("json_parse", 0)
                    for counts in self.error_counts_by_subagent.values()
                ),
                "validation": sum(
                    counts.get("validation", 0)
                    for counts in self.error_counts_by_subagent.values()
                ),
                "timeout": sum(
                    counts.get("timeout", 0)
                    for counts in self.error_counts_by_subagent.values()
                ),
            }
        }

    def get_cost_summary(self) -> Dict[str, Any]:
        """Get cost summary."""
        return {
            "total_cost_usd": round(self.total_cost, 6),
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "avg_cost_per_call": round(self.total_cost / max(self.total_calls, 1), 6),
            "avg_tokens_per_call": round(self.total_tokens / max(self.total_calls, 1), 1)
        }

    def get_round_summary(self, round_index: int, agent_role: str) -> Dict[str, Any]:
        """Get summary for a specific round and agent."""
        round_calls = [
            r for r in self.call_records
            if r.round_index == round_index and r.agent_role == agent_role
        ]

        return {
            "round": round_index,
            "agent_role": agent_role,
            "total_calls": len(round_calls),
            "total_cost": sum(r.cost_usd for r in round_calls),
            "total_time": sum(r.inference_time_seconds for r in round_calls),
            "calls_by_phase": {
                phase: len([r for r in round_calls if r.phase == phase])
                for phase in [1, 2, 3, 4]
            },
            "errors": {
                "json_parse": sum(1 for r in round_calls if r.error_type == "json_parse"),
                "validation": sum(1 for r in round_calls if r.error_type == "validation"),
                "timeout": sum(1 for r in round_calls if r.error_type == "timeout")
            },
            "valid_calls": sum(1 for r in round_calls if r.is_valid)
        }

    def save_to_file(self, filepath: str):
        """Save all MAKER metrics to JSON file."""
        metrics_data = {
            "summary": {
                "total_calls": self.total_calls,
                "total_cost_usd": round(self.total_cost, 6),
                "total_tokens": self.total_tokens,
            },
            "error_summary": self.get_error_summary(),
            "cost_summary": self.get_cost_summary(),
            "round_summaries": self.round_summaries,
            "detailed_calls": [r.to_dict() for r in self.call_records]
        }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(metrics_data, f, indent=2)

    def save_microstep_log(
        self,
        round_index: int,
        agent_role: str,
        phase_results: Dict[int, Dict[str, Any]],
        final_decision: Dict[str, Any],
        results_folder: str
    ):
        """Save detailed microstep log for a single decision."""
        microstep_folder = os.path.join(results_folder, "maker_microsteps")
        os.makedirs(microstep_folder, exist_ok=True)

        filename = f"round_{round_index:02d}_{agent_role.lower()}.json"
        filepath = os.path.join(microstep_folder, filename)

        log_data = {
            "round_index": round_index,
            "agent_role": agent_role,
            "timestamp": datetime.now().isoformat(),
            "phases": {
                f"phase_{phase}": results
                for phase, results in phase_results.items()
            },
            "final_decision": final_decision,
            "metrics": self.get_round_summary(round_index, agent_role)
        }

        with open(filepath, 'w') as f:
            json.dump(log_data, f, indent=2)

    def reset_for_new_round(self):
        """Optional: Reset per-round counters while keeping cumulative totals."""
        # This is optional - can be used if you want to track per-round
        # without accumulating all call records
        pass

    def print_summary(self):
        """Print a summary to console."""
        print("\n" + "=" * 60)
        print("MAKER DECOMPOSITION SUMMARY")
        print("=" * 60)
        print(f"Total LLM Calls: {self.total_calls}")
        print(f"Total Cost: ${self.total_cost:.4f}")
        print(f"Total Tokens: {self.total_tokens:,}")
        print(f"Avg Cost/Call: ${self.total_cost / max(self.total_calls, 1):.6f}")
        print("\nErrors by Sub-Agent:")
        for agent, counts in self.error_counts_by_subagent.items():
            if counts["total"] > 0:
                print(f"  {agent}: {counts}")
        print("=" * 60 + "\n")
