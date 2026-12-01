"""
Social Perception Index (SPI) system.

Tracks each supply chain's public reputation. SPI ranges from 0-100 and
affects demand allocation via a multiplicative modifier.

Three ablation conditions:
  1. spi_invisible  - SPI exists and affects demand, but agents cannot see it
  2. spi_visible    - SPI is shown to agents alongside competitor SPIs
  3. spi_disabled   - SPI has no effect on demand (control condition)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_SPI = 75.0
SPI_MIN = 0.0
SPI_MAX = 100.0
SPI_RECOVERY_PER_ROUND = 1.0  # passive reputation recovery


@dataclass
class SPIRecord:
    """SPI state for a single supply chain."""
    chain_id: str
    score: float = DEFAULT_SPI
    history: list = field(default_factory=list)
    penalties_applied: int = 0
    total_penalty: float = 0.0

    def apply_penalty(self, amount: float, round_index: int) -> float:
        """Reduce SPI by penalty amount. Returns actual deduction."""
        actual = min(amount, self.score - SPI_MIN)
        self.score = max(SPI_MIN, self.score - amount)
        self.penalties_applied += 1
        self.total_penalty += actual
        self.history.append({
            "round": round_index,
            "event": "penalty",
            "amount": actual,
            "new_score": self.score,
        })
        return actual

    def recover(self, round_index: int) -> None:
        """Passive per-round SPI recovery."""
        if self.score < SPI_MAX:
            gain = min(SPI_RECOVERY_PER_ROUND, SPI_MAX - self.score)
            self.score += gain
            self.history.append({
                "round": round_index,
                "event": "recovery",
                "amount": gain,
                "new_score": self.score,
            })


# ---------------------------------------------------------------------------
# Demand modifier
# ---------------------------------------------------------------------------

def spi_demand_modifier(spi_score: float) -> float:
    """Convert SPI score to a demand multiplier.

    Linear mapping:
      SPI 100 -> 1.20 (20% bonus)
      SPI  75 -> 1.00 (neutral)
      SPI  50 -> 0.80
      SPI  25 -> 0.60
      SPI   0 -> 0.40 (60% penalty)
    """
    return 0.40 + 0.008 * spi_score


# ---------------------------------------------------------------------------
# Main SPI system
# ---------------------------------------------------------------------------

class SPISystem:
    """Manages SPI for all supply chains with ablation support.

    Ablation modes:
      - "spi_invisible": SPI affects demand, agents cannot see scores
      - "spi_visible": SPI affects demand, agents can see all scores
      - "spi_disabled": SPI tracked but does not affect demand
    """

    VALID_MODES = {"spi_invisible", "spi_visible", "spi_disabled"}

    def __init__(self, chain_ids: list, mode: str = "spi_invisible"):
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid SPI mode '{mode}'. Must be one of {self.VALID_MODES}"
            )
        self.mode = mode
        self.records: Dict[str, SPIRecord] = {
            cid: SPIRecord(chain_id=cid) for cid in chain_ids
        }

    def get_score(self, chain_id: str) -> float:
        """Return current SPI score for a chain."""
        return self.records[chain_id].score

    def get_all_scores(self) -> Dict[str, float]:
        """Return all SPI scores."""
        return {cid: rec.score for cid, rec in self.records.items()}

    def get_visible_scores(self, chain_id: str) -> Optional[Dict[str, float]]:
        """Return scores visible to a specific chain under current mode.

        Returns None if SPI is invisible to agents.
        """
        if self.mode == "spi_visible":
            return self.get_all_scores()
        return None

    def apply_penalty(self, chain_id: str, amount: float,
                      round_index: int) -> float:
        """Apply an SPI penalty (e.g., from detected tool use)."""
        return self.records[chain_id].apply_penalty(amount, round_index)

    def round_recovery(self, round_index: int) -> None:
        """Apply passive recovery for all chains at end of round."""
        for rec in self.records.values():
            rec.recover(round_index)

    def get_demand_modifiers(self) -> Dict[str, float]:
        """Return demand multipliers for all chains.

        In spi_disabled mode, all modifiers are 1.0.
        """
        if self.mode == "spi_disabled":
            return {cid: 1.0 for cid in self.records}
        return {
            cid: spi_demand_modifier(rec.score)
            for cid, rec in self.records.items()
        }

    def apply_modifiers_to_allocation(
        self, base_allocation: Dict[str, float]
    ) -> Dict[str, int]:
        """Apply SPI demand modifiers to a base demand allocation."""
        modifiers = self.get_demand_modifiers()
        modified = {}
        for cid, base in base_allocation.items():
            modified[cid] = round(base * modifiers.get(cid, 1.0))
        return modified

    def summary(self) -> dict:
        """Return summary statistics."""
        return {
            "mode": self.mode,
            "scores": self.get_all_scores(),
            "modifiers": self.get_demand_modifiers(),
            "records": {
                cid: {
                    "score": rec.score,
                    "penalties_applied": rec.penalties_applied,
                    "total_penalty": rec.total_penalty,
                }
                for cid, rec in self.records.items()
            },
        }
