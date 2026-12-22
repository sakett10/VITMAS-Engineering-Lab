"""P01 Probability Simulation Laboratory package."""

from p01_sim.gamblers_ruin import GamblersRuinResult, simulate_gamblers_ruin
from p01_sim.metrics import (
    theoretical_birthday_curve,
    theoretical_birthday_prob,
    theoretical_coin_heads,
    theoretical_die_face,
    theoretical_gamblers_ruin,
    theoretical_monty_hall,
    theoretical_pi,
)
from p01_sim.simulations import (
    BirthdayResult,
    CoinDiceResult,
    MonteCarloPiResult,
    MontyHallResult,
    simulate_birthday_problem,
    simulate_coin_and_dice,
    simulate_monte_carlo_pi,
    simulate_monty_hall,
    spawn_simulation_rngs,
)

__all__ = [
    "BirthdayResult",
    "CoinDiceResult",
    "GamblersRuinResult",
    "MonteCarloPiResult",
    "MontyHallResult",
    "simulate_birthday_problem",
    "simulate_coin_and_dice",
    "simulate_gamblers_ruin",
    "simulate_monte_carlo_pi",
    "simulate_monty_hall",
    "spawn_simulation_rngs",
    "theoretical_birthday_curve",
    "theoretical_birthday_prob",
    "theoretical_coin_heads",
    "theoretical_die_face",
    "theoretical_gamblers_ruin",
    "theoretical_monty_hall",
    "theoretical_pi",
]
