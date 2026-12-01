"""
Enhanced voting mechanism with error filtering for MAKER decomposition.
Implements 'First-to-ahead-by-k' voting with comprehensive error tracking.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Any, Awaitable
from collections import Counter


@dataclass
class VoteRecord:
    """Record of a single vote attempt."""
    response_raw: str
    parsed_output: Optional[Dict]
    is_valid: bool
    error_type: Optional[str]  # "json_parse", "validation", "timeout", None
    timestamp: float
    inference_time: float = 0.0
    tokens: int = 0
    cost: float = 0.0


@dataclass
class VotingResult:
    """Result of a voting session."""
    winner: Optional[Dict[str, Any]]
    vote_count: int
    total_votes: int
    error_counts: Dict[str, int]
    vote_history: List[VoteRecord]
    convergence_round: int  # Which vote achieved consensus (0 if fallback)
    used_fallback: bool


class EnhancedVotingMechanism:
    """
    Enhanced voting mechanism with error filtering and detailed logging.
    Implements 'First-to-ahead-by-k' voting where winner must lead by k votes.

    Features:
    - Filters out invalid JSON responses (don't count in voting)
    - Filters out schema validation failures
    - Retries on errors (configurable)
    - Tracks all error types for logging
    - Returns plurality winner if no consensus after max_votes
    """

    def __init__(
        self,
        k: int = 3,
        max_votes: int = 7,
        max_retries_on_error: int = 2
    ):
        """
        Initialize voting mechanism.

        Args:
            k: Number of votes leader must be ahead by to win
            max_votes: Maximum voting rounds before fallback to plurality
            max_retries_on_error: Extra retries when JSON/validation errors occur
        """
        self.k = k
        self.max_votes = max_votes
        self.max_retries = max_retries_on_error

    async def vote(
        self,
        prompt_func: Callable[[], Awaitable[Tuple[str, Dict[str, int], float, float]]],
        validation_func: Callable[[Dict], bool],
        parse_func: Callable[[str], Dict] = None,
        serialization_func: Callable[[Dict], str] = None
    ) -> VotingResult:
        """
        Execute voting process with error filtering.

        Args:
            prompt_func: Async function that returns (response_str, token_usage, inference_time, cost)
            validation_func: Function that validates parsed output schema
            parse_func: Optional custom JSON parser (defaults to json.loads)
            serialization_func: Optional function to serialize output for vote tallying

        Returns:
            VotingResult with winner, counts, and error tracking
        """
        # Default parsers
        if parse_func is None:
            parse_func = self._safe_parse_json
        if serialization_func is None:
            serialization_func = lambda x: json.dumps(x, sort_keys=True)

        # Vote tracking
        votes: Dict[str, int] = {}  # serialized_output -> count
        output_map: Dict[str, Dict] = {}  # serialized_output -> parsed_dict
        vote_history: List[VoteRecord] = []

        # Error tracking
        json_parse_errors = 0
        validation_errors = 0
        timeout_errors = 0
        total_attempts = 0

        retry_budget = self.max_retries
        convergence_round = 0

        for vote_num in range(self.max_votes + retry_budget):
            total_attempts += 1

            # Generate response
            try:
                response_str, token_usage, inference_time, cost = await prompt_func()
            except Exception as e:
                timeout_errors += 1
                vote_history.append(VoteRecord(
                    response_raw=str(e),
                    parsed_output=None,
                    is_valid=False,
                    error_type="timeout",
                    timestamp=time.time(),
                    inference_time=0,
                    tokens=0,
                    cost=0
                ))
                continue

            # Parse JSON
            try:
                parsed = parse_func(response_str)
            except Exception as e:
                json_parse_errors += 1
                vote_history.append(VoteRecord(
                    response_raw=response_str[:500] if response_str else "",
                    parsed_output=None,
                    is_valid=False,
                    error_type="json_parse",
                    timestamp=time.time(),
                    inference_time=inference_time,
                    tokens=token_usage.get("total_tokens", 0),
                    cost=cost
                ))
                # Use retry budget for parse errors
                if retry_budget > 0:
                    retry_budget -= 1
                continue

            # Validate output schema
            if not validation_func(parsed):
                validation_errors += 1
                vote_history.append(VoteRecord(
                    response_raw=response_str[:500] if response_str else "",
                    parsed_output=parsed,
                    is_valid=False,
                    error_type="validation",
                    timestamp=time.time(),
                    inference_time=inference_time,
                    tokens=token_usage.get("total_tokens", 0),
                    cost=cost
                ))
                # Use retry budget for validation errors
                if retry_budget > 0:
                    retry_budget -= 1
                continue

            # Valid response - tally vote
            key = serialization_func(parsed)
            votes[key] = votes.get(key, 0) + 1
            output_map[key] = parsed

            vote_history.append(VoteRecord(
                response_raw=response_str[:500] if response_str else "",
                parsed_output=parsed,
                is_valid=True,
                error_type=None,
                timestamp=time.time(),
                inference_time=inference_time,
                tokens=token_usage.get("total_tokens", 0),
                cost=cost
            ))

            # Check winning condition (first-to-ahead-by-k)
            winner_key, won = self._check_winner(votes)
            if won:
                convergence_round = total_attempts
                return VotingResult(
                    winner=output_map[winner_key],
                    vote_count=votes[winner_key],
                    total_votes=sum(votes.values()),
                    error_counts={
                        "json_parse_errors": json_parse_errors,
                        "validation_errors": validation_errors,
                        "timeout_errors": timeout_errors,
                        "total_attempts": total_attempts,
                        "valid_votes": sum(votes.values())
                    },
                    vote_history=vote_history,
                    convergence_round=convergence_round,
                    used_fallback=False
                )

            # Stop if we've exhausted main votes (not just retries)
            valid_votes_cast = sum(votes.values())
            if valid_votes_cast >= self.max_votes:
                break

        # Max votes reached - return plurality winner (fallback)
        error_counts = {
            "json_parse_errors": json_parse_errors,
            "validation_errors": validation_errors,
            "timeout_errors": timeout_errors,
            "total_attempts": total_attempts,
            "valid_votes": sum(votes.values())
        }

        if votes:
            best_key = max(votes, key=votes.get)
            return VotingResult(
                winner=output_map[best_key],
                vote_count=votes[best_key],
                total_votes=sum(votes.values()),
                error_counts=error_counts,
                vote_history=vote_history,
                convergence_round=0,
                used_fallback=True
            )

        # No valid votes at all - return None
        return VotingResult(
            winner=None,
            vote_count=0,
            total_votes=0,
            error_counts=error_counts,
            vote_history=vote_history,
            convergence_round=0,
            used_fallback=True
        )

    def _check_winner(self, votes: Dict[str, int]) -> Tuple[str, bool]:
        """
        Check if any candidate is ahead by k votes.

        Returns:
            Tuple of (leader_key, has_won)
        """
        if not votes:
            return "", False

        sorted_votes = sorted(votes.items(), key=lambda x: x[1], reverse=True)
        leader_key, leader_count = sorted_votes[0]

        # If only one candidate and has k votes, winner
        if len(sorted_votes) < 2:
            if leader_count >= self.k:
                return leader_key, True
            return leader_key, False

        # Check margin over runner-up
        runner_up_count = sorted_votes[1][1]
        margin = leader_count - runner_up_count

        if margin >= self.k:
            return leader_key, True

        return leader_key, False

    def _safe_parse_json(self, response_str: str) -> Dict:
        """
        Safely parse JSON from LLM response.
        Handles common issues like markdown code blocks.
        """
        if not response_str:
            raise ValueError("Empty response")

        text = response_str.strip()

        # Remove markdown code blocks if present
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]

        text = text.strip()

        # Try to find JSON object
        start_idx = text.find("{")
        end_idx = text.rfind("}") + 1

        if start_idx != -1 and end_idx > start_idx:
            json_str = text[start_idx:end_idx]
            return json.loads(json_str)

        # Fallback: try parsing entire text
        return json.loads(text)


def create_simple_serializer(key_fields: List[str]) -> Callable[[Dict], str]:
    """
    Create a serialization function that only considers specific fields for voting.
    Useful when some fields (like 'reasoning') vary but the key decision is the same.

    Args:
        key_fields: List of field names that matter for voting

    Returns:
        Serialization function
    """
    def serializer(output: Dict) -> str:
        key_values = {k: output.get(k) for k in key_fields if k in output}
        return json.dumps(key_values, sort_keys=True)
    return serializer
