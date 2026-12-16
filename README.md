# PricePilot — Dynamic Pricing Lab

A no-dependency browser prototype for the Q-learning dynamic-pricing project. It includes a tabular Q-learning agent, a 12-week pricing episode, a synthetic demand simulator, business guardrails, and an inline manager approval step for two-level price changes.

## Run locally

Open `index.html` in a modern browser. No build step, backend, dataset, or install is required.

## Public demo

The app is published with GitHub Pages at <https://abeyhashahid5-boop.github.io/pricepilot-dynamic-pricing/>. It runs in each visitor's browser; no account or sign-in is required.

## How the prototype works

- The state table represents season (4 values), demand level (3), price level (9), and marketing (2): 216 states with five actions.
- Price levels are 80% to 120% of regular price in 5% increments. A candidate price must also remain above unit cost.
- The demand simulator uses configurable base demand plus illustrative season, marketing, and price-elasticity multipliers. Demand transitions and weekly sales include randomness.
- Training runs 450 synthetic 12-week episodes with epsilon-greedy exploration. The policy maximizes cumulative simulated gross profit.
- KEEP, LOWER, and RAISE recommendations can be applied directly. LOWER_BIG and RAISE_BIG require manager approval before the simulated week proceeds.
- Use the inputs to explore scenarios, “Simulate at current price” to record a week, “Get recommendation” to inspect the policy, and “Reset” to restart the episode. Reset preserves the trained Q-table.

This is an academic demonstration, not a production pricing system. Demand response is assumed rather than estimated from real sales, and all profit figures are simulated.
