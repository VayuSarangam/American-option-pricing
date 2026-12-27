# American Option Pricing with Monte Carlo & JAX

## Project Overview

Priced an American put option using Least-Squares Monte Carlo (LSMC), JAX, and neural networks. Compared exercise policies using independent Monte Carlo simulations.

## Technologies
- Python
- NumPy
- JAX
- Optax
- Pandas
- Matplotlib

## Methodology
- Simulated stock prices using risk-neutral Geometric Brownian Motion.
- Estimated continuation values using Chebyshev polynomial regression.
- Implemented JIT-compiled pricing functions in JAX.
- Trained multilayer perceptrons using Adam optimization.
- Evaluated frozen exercise policies on independent test paths.

## Results

| Method | Estimated Option Price |
|---|---:|
| Chebyshev LSMC | $4.4691 |
| Joint MLPs | $4.4271 |

## Installation

```bash
pip install numpy pandas matplotlib jax optax keras flatbuffers
