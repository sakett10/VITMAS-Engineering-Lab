# P05: Lotka-Volterra Predator-Prey Model (Applied Maths Task 2)

Implementation of the Lotka-Volterra ODE system ($\dot{x} = \alpha x - \beta xy$, $\dot{y} = \delta xy - \gamma y$) using exact PDF parameters ($\alpha=0.5, \beta=0.02, \gamma=0.3, \delta=0.01, x_0=40, y_0=9, t \in [0, 100], \Delta t=0.01$).

## Setup & Execution

```powershell
..\..\.venv\Scripts\Activate.ps1
python -m pip install --no-deps -e .
python -m p05_lv.cli --output outputs/summary.json
python -m pytest -v
```

## Results (`outputs/summary.json`)

- **Coexistence Equilibrium**: $(x^*, y^*) = (\gamma/\delta, \alpha/\beta) = (30.0, 25.0)$.
- **RK4 ($\Delta t = 0.01$)**: Max Hamiltonian drift $= 8.44 \times 10^{-12}$ (closed periodic orbit).
- **Forward Euler ($\Delta t = 0.01$)**: Max Hamiltonian drift $= 3.25 \times 10^{-2}$ (spirals outward).
- **Step Refinement ($t_{\text{end}}=20$, $\Delta t \in \{0.04, 0.02, 0.01\}$ vs. SciPy DOP853)**: Euler observed order $\approx 1.0$, RK4 observed order $\approx 4.0$.
- **Plots**: [`outputs/population_vs_time.png`](outputs/population_vs_time.png), [`outputs/phase_portrait.png`](outputs/phase_portrait.png).
