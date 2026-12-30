# PROJECT CHRONOS — Orbital Mission Prototype

A scientific-computing prototype for two-dimensional orbital motion, propulsion, and relativistic clock comparisons.

## Scope and scientific status

- **Implemented:** special-relativistic time dilation for constant velocity.
- **Implemented:** Schwarzschild gravitational clock-rate factor for a stationary clock outside a spherical, nonrotating mass.
- **Implemented:** radial Schwarzschild proper-time rate for a moving clock, using Schwarzschild coordinate time and radial coordinate velocity.
- **Implemented:** a fixed-step fourth-order Runge–Kutta integrator for radial motion with Newtonian gravity, constant thrust, ideal rocket-equation fuel use, and a minimum-radius stop.
- **Implemented:** an ideal two-impulse Hohmann-transfer planner and coast integrator between circular orbits, including fuel budgeting with the ideal rocket equation and arrival circularization.
- **Implemented:** a fixed-step fourth-order Runge–Kutta 2D orbital integrator with Newtonian gravity, constant-magnitude thrust, ideal rocket-equation fuel use, and destination/surface events.
- **Implemented:** circular-orbit initialization, prograde/retrograde/radial thrust directions, and Schwarzschild proper-time accumulation along the orbital trajectory. The path dynamics are Newtonian, not a self-consistent relativistic trajectory.
- **Implemented:** an interactive Matplotlib orbit dashboard with controls for duration, thrust, fuel, thrust direction, and destination altitude.
- **Implemented:** CSV and JSON exports containing sampled radius/altitude, Cartesian position and velocity, fuel, acceleration, mass, thrust, and clock data.
- **Research catalog:** multiverse-related hypotheses now distinguish claims, evidence, observable predictions, test methods, model-specific falsification criteria, limitations, and source references. The catalog does not simulate or enable travel between universes.

This is an educational simulation, not flight software. It omits atmosphere, staging, multi-body perturbations, and relativistic trajectory dynamics; it should not be used for navigation or engineering decisions.

## Requirements

Python 3.9 or newer is recommended.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

From this folder, launch the interactive Earth mission dashboard:

```bash
.venv/bin/python main.py
```

The default run plans an ideal transfer from a 400 km circular Earth orbit to a 1,000 km circular orbit. The terminal reports both burns, total delta-v, transfer time, fuel use, and the final circular speed. The dashboard plots the coast path, Earth, and destination orbit. Adjust initial altitude, destination altitude, and fuel, then press **Plan transfer** to recompute it.

Mission settings and exports can also be supplied from the command line:

```bash
.venv/bin/python main.py --initial-altitude-km 400 \
  --target-altitude-km 1000 --dry-mass-kg 2000 --fuel-kg 8000 \
  --specific-impulse-s 300 --csv mission.csv --json mission.json
```

Use `--no-plot` to run or export from a terminal without opening the dashboard.

## Run tests

```bash
.venv/bin/python tests/test_physics.py
```

Or use unittest discovery:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Model assumptions

The Schwarzschild clock-rate models assume:
- a spherical, nonrotating, uncharged central mass;
- an exterior region, `r > 2GM/c²`;
- coordinate time `t` and Schwarzschild coordinates.

The Hohmann planner assumes instantaneous tangential burns at the departure and arrival points of a two-body transfer ellipse, with a coast lasting half the transfer orbit's period. Fuel estimates use the ideal rocket equation. The plotted trajectory is numerically integrated with Newtonian gravity; proper time uses the equatorial Schwarzschild rate along that Newtonian path, including radial and tangential velocity. This is a useful orbital-mechanics baseline, not a flight-ready transfer design: it omits finite burn durations, perturbations, atmosphere, navigation errors, and spacecraft engineering constraints.

The multiverse catalog is a structured research guide, not evidence that other universes exist. A theory's supporting evidence, where it exists, is not automatically evidence for other universes. Null results can constrain a specific model or parameter range without disproving an entire framework. There is no experimentally supported method for traveling to another universe; the simulator does not model or enable multiverse travel.

## Project map

```text
chronos/
  constants.py
  relativity.py
  gravity.py
  mission.py
  multiverse.py
  visualization.py
tests/
  test_physics.py
main.py
```
