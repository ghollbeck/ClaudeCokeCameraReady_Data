"""
MAKER-Style Enhanced Decomposition Module for MIT Beer Game.

This module implements a 12 sub-agent decomposition system with:
- LLM-based meta-controller orchestrating all sub-agents
- Voting mechanism with error filtering
- Sequential prompt updating based on previous phase results
- Comprehensive logging of costs, errors, and microsteps
"""

from .data_structures import (
    PhaseContext,
    MAKERDecisionOutput,
    SubAgentResult,
    SubAgentMetrics,
)
from .voting import EnhancedVotingMechanism
from .sub_agents import SUB_AGENT_CONFIGS, SubAgentConfig
from .meta_controller import MAKERMetaController
from .maker_logging import MAKERLogger

__all__ = [
    "MAKERMetaController",
    "PhaseContext",
    "MAKERDecisionOutput",
    "SubAgentResult",
    "SubAgentMetrics",
    "EnhancedVotingMechanism",
    "SUB_AGENT_CONFIGS",
    "SubAgentConfig",
    "MAKERLogger",
]
