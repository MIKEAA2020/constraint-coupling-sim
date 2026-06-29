#!/usr/bin/env python3
"""
Corrected Simulation: Iterative‑Refinement Coupled Architecture
================================================================
Implements the Constraint‑Coupling Principles' intended mechanism:
a child candidate inherits its parent's passed tests with high
probability (p_keep = 0.9) and attempts to repair failed tests
with probability p_fix = 0.4.  This contrasts with an independent
fresh‑draw version, which modelled a brute‑force retry strategy.

All other components – beam, verifier, critic, stagnation‑triggered
backtracking, bounded budget – are as specified in the paper.
The monolithic baseline is unchanged.

Modelling assumptions (declared):
1. Per‑test success probability for an *initial* candidate is p = 0.6.
2. For a child, each test that the parent passed remains passed with
   probability p_keep = 0.9; each test that the parent failed flips to
   passed with probability p_fix = 0.4.  Tests are independent.
3. Architecture parameters: k=3, d=10, bt_budget=5, n_trials=50, seed=42.
4. The critic uses the true number of passed tests; in a real system
   this would be a heuristic estimate.
5. Backtracking is triggered by beam‑quality stagnation (no improvement
   for 2 consecutive steps).
6. The theoretical upper bound for the coupled architecture remains
   1−(1−p^N)^48, which assumes independent fresh draws – we keep it
   for comparison to show that inheritance outperforms independent retries.

We compare:
  - Monolithic (single shot)
  - Coupled with inheritance (this script)
"""

import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional

# ─── Parameters ──────────────────────────────────────────────────────────────
SEED       = 42
P          = 0.6          # per‑test success probability for initial candidate
P_KEEP     = 0.9          # probability a child inherits a passed test
P_FIX      = 0.4          # probability a child repairs a failed test
K          = 3            # beam width
D          = 10           # maximum search depth
BT_BUDGET  = 5            # per‑trial backtracking budget
N_TRIALS   = 50           # independent trials per condition
N_VALUES   = list(range(2, 21, 2))   # [2,4,6,…,20]

TOTAL_BUDGET = K * (1 + D + BT_BUDGET)   # 48

# ─── Primitives ──────────────────────────────────────────────────────────────

def generate_initial_candidate(N: int) -> tuple:
    """Fresh independent candidate (used at trial start and after backtrack)."""
    return tuple(random.random() < P for _ in range(N))

def generate_child(parent: tuple) -> tuple:
    """Iterative refinement with partial‑constraint inheritance.
    For each test:
      - if parent passed it → child passes with prob P_KEEP
      - if parent failed it → child passes with prob P_FIX
    """
    child = []
    for parent_passed in parent:
        if parent_passed:
            child.append(random.random() < P_KEEP)
        else:
            child.append(random.random() < P_FIX)
    return tuple(child)

def critic_score(c: tuple) -> int:
    return sum(c)

def verifier(c: tuple) -> bool:
    return all(c)

# ─── Monolithic baseline (unchanged) ──────────────────────────────────────────

def monolithic_trial(N: int) -> Tuple[bool, int]:
    c = generate_initial_candidate(N)
    return verifier(c), 1

# ─── Coupled architecture with inheritance ────────────────────────────────────

def coupled_trial(N: int) -> Tuple[bool, int, int]:
    gen_calls  = 0
    backtracks = 0

    def fresh_beam() -> List[tuple]:
        nonlocal gen_calls
        batch = [generate_initial_candidate(N) for _ in range(K)]
        gen_calls += K
        return sorted(batch, key=critic_score, reverse=True)

    beam   = fresh_beam()
    best_q = critic_score(beam[0])
    stag   = 0

    if verifier(beam[0]):
        return True, 0, gen_calls

    for _ in range(D):
        # Generator: produce K children, one per beam member
        children = []
        for parent in beam:
            child = generate_child(parent)
            gen_calls += 1
            children.append(child)

        # Verifier pass
        for c in children:
            if verifier(c):
                return True, backtracks, gen_calls

        # Critic: merge beam + children, retain top‑K
        combined = sorted(beam + children, key=critic_score, reverse=True)
        beam     = combined[:K]
        new_q    = critic_score(beam[0])

        if new_q <= best_q:
            stag += 1
        else:
            best_q = new_q
            stag   = 0

        if stag >= 2:
            if backtracks < BT_BUDGET:
                backtracks += 1
                stag        = 0
                beam        = fresh_beam()
                if verifier(beam[0]):
                    return True, backtracks, gen_calls
                best_q = critic_score(beam[0])
            else:
                break

    return False, backtracks, gen_calls

# ─── Experiment runner (same structure as before) ─────────────────────────────

def run_experiment() -> Dict:
    random.seed(SEED)
    out: Dict = {
        'N': N_VALUES,
        'mono_success': [],
        'mono_theory': [P**N for N in N_VALUES],
        'coupled_success': [],
        # Keep the independent‑retry UB for reference
        'coupled_theory': [1 - (1 - P**N)**TOTAL_BUDGET for N in N_VALUES],
        'coupled_backtracks': [],
        'mono_calls': [],
        'coupled_calls': [],
    }
    for N in N_VALUES:
        m_ok = c_ok = m_c = c_c = c_bt = 0
        for _ in range(N_TRIALS):
            ok, calls = monolithic_trial(N)
            m_ok += int(ok)
            m_c  += calls
            ok, bt, calls = coupled_trial(N)
            c_ok += int(ok)
            c_bt += bt
            c_c  += calls
        out['mono_success'].append(m_ok / N_TRIALS)
        out['coupled_success'].append(c_ok / N_TRIALS)
        out['coupled_backtracks'].append(c_bt / N_TRIALS)
        out['mono_calls'].append(m_c / N_TRIALS)
        out['coupled_calls'].append(c_c / N_TRIALS)
    return out

# ─── Summary table ────────────────────────────────────────────────────────────

def print_table(out: Dict) -> None:
    header = (f"{'N':>3}  {'Mono P(S)':>10}  {'Theory p^N':>11}  "
              f"{'Coupled P(S)':>13}  {'Indep‑retry UB':>13}  "
              f"{'Avg BT':>7}  {'Mono calls':>11}  {'Coupled calls':>14}")
    print(header)
    print('─' * len(header))
    for i, N in enumerate(out['N']):
        print(f"{N:>3}  "
              f"{out['mono_success'][i]:>10.4f}  "
              f"{out['mono_theory'][i]:>11.6f}  "
              f"{out['coupled_success'][i]:>13.4f}  "
              f"{out['coupled_theory'][i]:>13.6f}  "
              f"{out['coupled_backtracks'][i]:>7.3f}  "
              f"{out['mono_calls'][i]:>11.2f}  "
              f"{out['coupled_calls'][i]:>14.2f}")
    print()
    print("Columns:")
    print("  Mono P(S)      = empirical success probability, monolithic baseline")
    print("  Theory p^N     = analytical P(success) = p^N")
    print("  Coupled P(S)   = empirical success probability, coupled (inheritance)")
    print(f"  Indep‑retry UB = 1−(1−p^N)^{TOTAL_BUDGET} (independent‑retry upper bound for reference)")
    print("  Avg BT         = mean backtracking events per trial (coupled)")
    print("  Mono calls     = mean generator calls per trial (always 1)")
    print("  Coupled calls  = mean generator calls per trial")

# ─── Plots ───────────────────────────────────────────────────────────────────

def plot_results(out: Dict) -> None:
    Ns = out['N']
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        f"Constraint‑Maintaining Architecture Simulation (Iterative Refinement)\n"
        f"p={P}  keep={P_KEEP}  fix={P_FIX}  |  k={K}  d={D}  bt={BT_BUDGET}  "
        f"trials={N_TRIALS}  seed={SEED}  max_calls={TOTAL_BUDGET}",
        fontsize=11
    )
    # Panel A
    ax = axes[0]
    ax.plot(Ns, out['mono_theory'],     '--', color='#e74c3c', lw=1.5, label=r'Mono theory $p^N$')
    ax.plot(Ns, out['mono_success'],    'o-', color='#c0392b', lw=2, ms=7, label='Mono empirical')
    ax.plot(Ns, out['coupled_theory'],  '--', color='#27ae60', lw=1.5,
            label=f'Indep‑retry UB 1‑(1‑p^N)^{TOTAL_BUDGET}')
    ax.plot(Ns, out['coupled_success'], 's-', color='#2471a3', lw=2, ms=7,
            label='Coupled (inheritance)')
    ax.set_xlabel('Constraints N', fontsize=11)
    ax.set_ylabel('P(success)', fontsize=11)
    ax.set_title('A – Success Probability vs N', fontsize=11)
    ax.set_yscale('log')
    ax.set_ylim(bottom=1e-4, top=3.0)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    # Panel B
    ax = axes[1]
    ax.plot(Ns, out['coupled_backtracks'], 'D-', color='#7d3c98', lw=2, ms=7,
            label='Avg backtracks / trial')
    ax.axhline(BT_BUDGET, color='grey', lw=1, ls='--', label=f'Budget cap = {BT_BUDGET}')
    ax.set_xlabel('Constraints N', fontsize=11)
    ax.set_ylabel('Mean backtracking events per trial', fontsize=11)
    ax.set_title('B – Backtracking Events vs N', fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim(bottom=-0.2)
    ax.grid(True, alpha=0.3)
    # Panel C
    ax = axes[2]
    ax.plot(Ns, out['mono_calls'],    'o-', color='#c0392b', lw=2, ms=7, label='Monolithic')
    ax.plot(Ns, out['coupled_calls'], 's-', color='#2471a3', lw=2, ms=7,
            label='Coupled (inheritance)')
    ax.axhline(TOTAL_BUDGET, color='grey', lw=1, ls='--', label=f'Max budget = {TOTAL_BUDGET}')
    ax.set_xlabel('Constraints N', fontsize=11)
    ax.set_ylabel('Mean generator calls per trial', fontsize=11)
    ax.set_title('C – Compute Budget vs N', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = '/mnt/user-data/outputs/constraint_sim_inheritance.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Plot saved → {path}")
    plt.close()

# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print(f"{'='*70}")
    print(f"  Iterative‑Refinement Coupled Architecture Simulation")
    print(f"  seed={SEED}  p={P}  keep={P_KEEP}  fix={P_FIX}  "
          f"k={K}  d={D}  bt={BT_BUDGET}  trials={N_TRIALS}")
    print(f"{'='*70}\n")
    out = run_experiment()
    print("── Results table ────────────────────────────────────────────────────")
    print_table(out)
    print("\n── Saving plot ──────────────────────────────────────────────────────")
    plot_results(out)
    print("\n── Empirical consistency checks ─────────────────────────────────────")
    for i, N in enumerate(out['N']):
        m = out['mono_success'][i]
        c = out['coupled_success'][i]
        bt = out['coupled_backtracks'][i]
        ok_dominance = c >= m
        print(f"  N={N:>2}: coupled({c:.4f}) >= mono({m:.4f})? "
              f"{'✓' if ok_dominance else '✗ VIOLATION'}   avg_bt={bt:.3f}")