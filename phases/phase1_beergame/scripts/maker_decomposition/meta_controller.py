"""
MAKER Meta-Controller for Beer Game Decomposition.

This module implements an LLM-based meta-controller that orchestrates
12 specialized sub-agents through 4 phases of reasoning.
"""

import asyncio
import json
import os
import time
from typing import Dict, List, Optional, Tuple, Any, Callable

from .data_structures import (
    PhaseContext,
    MAKERDecisionOutput,
    SubAgentResult,
    SubAgentMetrics,
)
from .voting import EnhancedVotingMechanism, VotingResult, create_simple_serializer
from .sub_agents import SUB_AGENT_CONFIGS, SubAgentConfig, get_sub_agents_by_phase
from .prompts import build_sub_agent_prompt
from .maker_logging import MAKERLogger


class MAKERMetaController:
    """
    LLM-based meta-controller for MAKER-style decomposition.

    Orchestrates 12 sub-agents through 4 phases:
    - Phase 1: Perception (InventoryAnalyzer, BacklogAnalyzer, FinancialAnalyzer)
    - Phase 2: Forecasting (DemandForecaster, BullwhipDetector, PatternRecognizer)
    - Phase 3: Strategy (TargetCalculator, RiskAssessor, CommunicationIntegrator)
    - Phase 4: Action (OrderCalculator, SolvencyChecker, FinalDecisionMaker)

    Each sub-agent uses voting for reliability, and results from earlier phases
    are fed into later phase prompts.
    """

    def __init__(
        self,
        voting_k: int = 3,
        max_votes: int = 7,
        max_retries_per_subagent: int = 2,
        temperature: float = 0.7,
        model_name: Optional[str] = None,
        llm_client: Any = None,
        human_log_file: Any = None,
        results_folder: Optional[str] = None
    ):
        """
        Initialize MAKER meta-controller.

        Args:
            voting_k: Votes ahead needed to win
            max_votes: Maximum votes per sub-agent
            max_retries_per_subagent: Extra retries on errors
            temperature: LLM temperature for sub-agents
            model_name: Model to use (defaults to global MODEL_NAME)
            llm_client: LLM client instance (defaults to global lite_client)
            human_log_file: File handle for human-readable logging
            results_folder: Folder for saving detailed logs
        """
        self.voting_k = voting_k
        self.max_votes = max_votes
        self.max_retries = max_retries_per_subagent
        self.temperature = temperature
        self.model_name = model_name
        self.llm_client = llm_client
        self.human_log_file = human_log_file
        self.results_folder = results_folder

        # Logger
        self.logger = MAKERLogger(results_folder)

        # Track current decision context
        self._current_agent_role: str = ""
        self._current_round: int = 0

    async def run_decomposed_decision(
        self,
        context: PhaseContext
    ) -> MAKERDecisionOutput:
        """
        Run all 12 sub-agents and return final decision.

        Args:
            context: PhaseContext with all agent state

        Returns:
            MAKERDecisionOutput with final decision and all sub-agent results
        """
        start_time = time.time()
        self._current_agent_role = context.agent_role
        self._current_round = context.round_index

        all_results: Dict[str, SubAgentResult] = {}
        phase_results: Dict[int, Dict[str, Dict]] = {}
        phase_metrics: Dict[int, Dict[str, float]] = {}

        # Log start
        self._log_human(f"\n{'='*70}")
        self._log_human(f"MAKER DECOMPOSITION - {context.agent_role} - Round {context.round_index}")
        self._log_human(f"{'='*70}\n")

        # Phase 1: Perception
        self._log_human(">>> PHASE 1: PERCEPTION & ANALYSIS")
        p1_start = time.time()
        p1_results, p1_sub_results = await self._run_phase(1, context, {})
        phase_results[1] = p1_results
        context.phase_1_results = p1_results
        all_results.update(p1_sub_results)
        phase_metrics[1] = {"time": time.time() - p1_start, "cost": sum(r.cost_usd for r in p1_sub_results.values())}

        # Phase 2: Forecasting (receives P1 results)
        self._log_human("\n>>> PHASE 2: FORECASTING")
        p2_start = time.time()
        p2_results, p2_sub_results = await self._run_phase(2, context, phase_results)
        phase_results[2] = p2_results
        context.phase_2_results = p2_results
        all_results.update(p2_sub_results)
        phase_metrics[2] = {"time": time.time() - p2_start, "cost": sum(r.cost_usd for r in p2_sub_results.values())}

        # Phase 3: Strategy (receives P1+P2 results)
        self._log_human("\n>>> PHASE 3: STRATEGY FORMATION")
        p3_start = time.time()
        p3_results, p3_sub_results = await self._run_phase(3, context, phase_results)
        phase_results[3] = p3_results
        context.phase_3_results = p3_results
        all_results.update(p3_sub_results)
        phase_metrics[3] = {"time": time.time() - p3_start, "cost": sum(r.cost_usd for r in p3_sub_results.values())}

        # Phase 4: Action (receives all previous results)
        self._log_human("\n>>> PHASE 4: ACTION SELECTION")
        p4_start = time.time()
        p4_results, p4_sub_results = await self._run_phase(4, context, phase_results)
        phase_results[4] = p4_results
        context.phase_4_results = p4_results
        all_results.update(p4_sub_results)
        phase_metrics[4] = {"time": time.time() - p4_start, "cost": sum(r.cost_usd for r in p4_sub_results.values())}

        # Extract final decision
        final_decision = p4_results.get("FinalDecisionMaker", {})
        if "order_quantity" not in final_decision:
            raise ValueError(f"FinalDecisionMaker did not return 'order_quantity'. Response: {final_decision}")
        order_quantity = int(final_decision["order_quantity"])
        confidence = float(final_decision.get("confidence", 0.5))
        rationale = final_decision.get("final_rationale", "No rationale provided")
        risk_assessment = final_decision.get("risk_assessment", "Unknown")
        expected_demand = int(final_decision.get("expected_demand_next_round",
                                                  p2_results.get("DemandForecaster", {}).get("expected_demand", 10)))

        # Calculate totals
        total_time = time.time() - start_time
        total_cost = sum(m["cost"] for m in phase_metrics.values())
        total_calls = sum(r.total_votes for r in all_results.values())

        # Error summary
        error_summary = {}
        for name, result in all_results.items():
            if not result.is_valid or result.error_type:
                error_summary[name] = {
                    "is_valid": result.is_valid,
                    "error_type": result.error_type,
                    "vote_count": result.vote_count,
                    "total_votes": result.total_votes
                }

        # Log completion
        self.logger.log_decision_complete(
            agent_role=context.agent_role,
            round_index=context.round_index,
            final_order=order_quantity,
            total_cost=total_cost,
            total_time=total_time,
            total_calls=total_calls,
            error_summary=error_summary
        )

        # Save microstep log
        if self.results_folder:
            self.logger.save_microstep_log(
                round_index=context.round_index,
                agent_role=context.agent_role,
                phase_results=phase_results,
                final_decision=final_decision,
                results_folder=self.results_folder
            )

        self._log_human(f"\n{'='*70}")
        self._log_human(f"FINAL DECISION: Order {order_quantity} units (confidence: {confidence:.2f})")
        self._log_human(f"Total Cost: ${total_cost:.4f} | Total Calls: {total_calls} | Time: {total_time:.1f}s")
        self._log_human(f"{'='*70}\n")

        return MAKERDecisionOutput(
            order_quantity=order_quantity,
            confidence=confidence,
            rationale=rationale,
            risk_assessment=risk_assessment,
            expected_demand_next_round=expected_demand,
            sub_agent_results=all_results,
            total_llm_calls=total_calls,
            total_cost_usd=total_cost,
            total_inference_time=total_time,
            error_summary=error_summary,
            phase_summaries={
                phase: {
                    "results": results,
                    "time": phase_metrics[phase]["time"],
                    "cost": phase_metrics[phase]["cost"]
                }
                for phase, results in phase_results.items()
            }
        )

    async def _run_phase(
        self,
        phase: int,
        context: PhaseContext,
        previous_results: Dict[int, Dict[str, Dict]]
    ) -> Tuple[Dict[str, Dict], Dict[str, SubAgentResult]]:
        """
        Run all sub-agents for a phase.

        Args:
            phase: Phase number (1-4)
            context: Current context
            previous_results: Results from previous phases

        Returns:
            Tuple of (voted_results, sub_agent_results)
        """
        sub_agents = get_sub_agents_by_phase(phase)
        voted_results: Dict[str, Dict] = {}
        sub_agent_results: Dict[str, SubAgentResult] = {}

        # Run sub-agents in this phase (could be parallel, but sequential for simplicity)
        for config in sub_agents:
            self._log_human(f"\n  Running {config.name}...")

            result = await self._run_sub_agent(
                config=config,
                context=context,
                previous_results=previous_results
            )

            sub_agent_results[config.name] = result

            if result.is_valid and result.parsed_output:
                voted_results[config.name] = result.parsed_output
                self._log_human(f"  ✓ {config.name}: {self._summarize_output(result.parsed_output)}")
            else:
                voted_results[config.name] = {}
                self._log_human(f"  ✗ {config.name}: FAILED ({result.error_type})")

            # Log phase completion
            self.logger.log_phase_complete(
                phase=phase,
                agent_role=context.agent_role,
                round_index=context.round_index,
                results=voted_results,
                phase_cost=sum(r.cost_usd for r in sub_agent_results.values()),
                phase_time=sum(r.inference_time for r in sub_agent_results.values())
            )

        return voted_results, sub_agent_results

    async def _run_sub_agent(
        self,
        config: SubAgentConfig,
        context: PhaseContext,
        previous_results: Dict[int, Dict[str, Dict]]
    ) -> SubAgentResult:
        """
        Run a single sub-agent with voting.

        Args:
            config: Sub-agent configuration
            context: Current context
            previous_results: Results from previous phases

        Returns:
            SubAgentResult with voted output
        """
        # Build prompt
        prompt_context = context.to_prompt_context(include_phases=config.depends_on_phases)
        prompt = build_sub_agent_prompt(
            sub_agent_name=config.name,
            context=prompt_context,
            phase_1_results=previous_results.get(1),
            phase_2_results=previous_results.get(2),
            phase_3_results=previous_results.get(3),
            phase_4_results=previous_results.get(4)
        )

        system_prompt = f"You are a specialized {config.name} sub-agent for the MIT Beer Game. " \
                       f"Your task: {config.description}. Return ONLY valid JSON."

        # Create voting mechanism
        voting = EnhancedVotingMechanism(
            k=self.voting_k,
            max_votes=self.max_votes,
            max_retries_on_error=self.max_retries
        )

        # Create serializer for this sub-agent (only consider key fields for voting)
        serializer = create_simple_serializer(config.key_output_fields)

        # Track timing
        start_time = time.time()
        total_cost = 0.0
        total_tokens = 0

        # Create the prompt function for voting
        async def prompt_func():
            nonlocal total_cost, total_tokens
            response, tokens, inf_time, cost = await self._call_llm(
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=self.temperature
            )
            total_cost += cost
            total_tokens += tokens.get("total_tokens", 0)

            # Log this call
            self.logger.log_sub_agent_call(
                sub_agent_name=config.name,
                phase=config.phase,
                agent_role=self._current_agent_role,
                round_index=self._current_round,
                prompt_tokens=tokens.get("prompt_tokens", 0),
                completion_tokens=tokens.get("completion_tokens", 0),
                inference_time=inf_time,
                cost=cost,
                vote_number=len(voting.vote_history) + 1 if hasattr(voting, 'vote_history') else 1,
                total_votes=self.max_votes,
                is_winning=False,  # Will be updated later
                is_valid=True,  # Tentative
                error_type=None,
                response_preview=response[:200] if response else ""
            )

            return response, tokens, inf_time, cost

        # Run voting
        voting_result = await voting.vote(
            prompt_func=prompt_func,
            validation_func=config.validation_func,
            serialization_func=serializer
        )

        total_time = time.time() - start_time

        # Build result
        return SubAgentResult(
            sub_agent_name=config.name,
            phase=config.phase,
            raw_response=voting_result.vote_history[-1].response_raw if voting_result.vote_history else "",
            parsed_output=voting_result.winner,
            is_valid=voting_result.winner is not None,
            error_type=None if voting_result.winner else "no_valid_votes",
            vote_count=voting_result.vote_count,
            total_votes=voting_result.total_votes,
            inference_time=total_time,
            token_usage={"total_tokens": total_tokens},
            cost_usd=total_cost
        )

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float
    ) -> Tuple[str, Dict[str, int], float, float]:
        """
        Make an LLM call.

        Returns:
            Tuple of (response_text, token_usage, inference_time, cost)
        """
        # Get the LLM client and model name
        if self.llm_client is None:
            # Import from llm_calls_mitb_game
            import sys
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            import llm_calls_mitb_game
            self.llm_client = llm_calls_mitb_game.lite_client
            if self.model_name is None:
                self.model_name = llm_calls_mitb_game.MODEL_NAME

        start_time = time.time()

        # Make the call - use the client's interface (system_prompt, user_prompt)
        response_data = await self.llm_client.chat_completion(
            model=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=500,
            agent_role=self._current_agent_role,
            round_index=self._current_round,
            decision_type="maker_sub_agent"
        )

        inference_time = time.time() - start_time

        # Extract response text - handle different response formats from different clients
        if isinstance(response_data, dict):
            # LiteLLM and OpenAI format
            choices = response_data.get("choices", [])
            if choices:
                response_text = choices[0].get("message", {}).get("content", "")
            else:
                # Anthropic/Bedrock format - check for 'content' key
                content = response_data.get("content", [])
                if content and isinstance(content, list):
                    response_text = content[0].get("text", "")
                else:
                    response_text = response_data.get("response", "")
            usage = response_data.get("usage", {})
            token_usage = {
                "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
                "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0)),
                "total_tokens": usage.get("total_tokens", 0)
            }
            if not token_usage["total_tokens"]:
                token_usage["total_tokens"] = token_usage["prompt_tokens"] + token_usage["completion_tokens"]
            cost = response_data.get("cost", 0.0)
            if not cost:
                # Estimate cost for gpt-4o-mini
                cost = (token_usage["prompt_tokens"] * 0.15 + token_usage["completion_tokens"] * 0.60) / 1_000_000
        else:
            response_text = str(response_data)
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            cost = 0.0

        # Add cost to global tracker
        run_id = os.environ.get("MITBG_RUN_ID")
        if run_id:
            try:
                import sys
                sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
                from cost_logger_mitb_game import add_cost
                add_cost(run_id, cost)
            except Exception:
                pass

        return response_text, token_usage, inference_time, cost

    def _log_human(self, message: str):
        """Log to human-readable log file."""
        if self.human_log_file:
            try:
                self.human_log_file.write(message + "\n")
                self.human_log_file.flush()
            except Exception:
                pass

    def _summarize_output(self, output: Dict) -> str:
        """Create a brief summary of sub-agent output."""
        if not output:
            return "No output"

        # Get key fields only
        key_parts = []
        for key, value in output.items():
            if key not in ["analysis", "reasoning", "rationale", "recommendation",
                          "final_rationale", "target_rationale", "calculation_breakdown"]:
                if isinstance(value, (int, float)):
                    key_parts.append(f"{key}={value}")
                elif isinstance(value, str) and len(value) < 20:
                    key_parts.append(f"{key}={value}")
                elif isinstance(value, bool):
                    key_parts.append(f"{key}={value}")

        return ", ".join(key_parts[:4]) if key_parts else "Output recorded"

    def get_logger(self) -> MAKERLogger:
        """Get the MAKER logger for external access."""
        return self.logger
