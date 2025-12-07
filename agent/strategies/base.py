"""
Business Investor Model - Base Decision Strategy

Abstract base class for investor decision-making strategies.
Implements Strategy Pattern for easy extension.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.agent import Agent
    from environment.environment import BusinessPatch


class DecisionStrategy(ABC):
    """
    Abstract base class for investor decision strategies.

    Different chapters in Railsback & Grimm use different strategies:
    - Chapter 10: Utility optimization (OptimizerStrategy)
    - Chapter 11: Satisficing (SatisficingStrategy)
    - Chapter 12: Learning-based (future)
    """

    @abstractmethod
    def choose_patch(
            self,
            investor: 'Agent',
            candidates: list
    ) -> 'BusinessPatch':
        """
        Choose which patch to move to (or stay in).

        Args:
            investor: The investor making the decision
            candidates: List of candidate BusinessPatch objects

        Returns:
            BusinessPatch: The chosen patch
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name for display."""
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}()"