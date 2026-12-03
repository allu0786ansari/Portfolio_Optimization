# ADR-01: A solver-independent problem IR is the contract between strategies and solvers

*Status:* Accepted (Phase 4-5)

## Context

Strategies, the quantum benchmark and the router need to hand the same problem to very different solvers (CVXPY/Clarabel, SCIP, simulated annealing, tabu, simulated bifurcation, QAOA-family simulators, poly-SA on HUBO).

## Decision

`pfo.quantum.ir.PortfolioIR` (P1 cardinality, P2 integer lots with turnover, P3 higher moments, P4 non-linear impact) compiles to QUBO/HUBO and to an exact SCIP model; `pfo.router.problem.PortfolioProblem` (pydantic, versioned schema) is the API contract and converts to the IR. Every solver adapter takes the IR and returns a certified result.

## Consequences

One problem instance can be benchmarked fairly across all solvers (Phase 4) and routed at run time (Phase 5). Cost: a compiler with penalty calibration and encodings to maintain; tested by exact-energy round trips in `tests/unit/test_phase4_quantum.py`.
