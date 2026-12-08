
# Duffing System data utilities for the parametric TTA template.

import numpy as np
from scipy.integrate import solve_ivp

def duffing_rhs(t, y, delta, alpha, beta, gamma, omega):
    x, xdot = y
    return np.array([xdot,
                     -delta * xdot - alpha * x - beta * x ** 3 + gamma * np.cos(omega * t)])

def generate_duffing_trajectory(mu, parameter_name="gamma", T=200.0, dt_solve=0.002,
                                substep=20, x0=(0.1, 0.0), delta=0.2, alpha=-1.0,
                                beta=1.0, gamma=0.3, omega=1.2):
    params = {"delta": delta, "alpha": alpha, "beta": beta, "gamma": gamma, "omega": omega}
    if parameter_name not in params:
        raise ValueError(f"parameter_name must be one of {list(params)}, got {parameter_name}")
    params[parameter_name] = mu
    t_eval = np.arange(0.0, T, dt_solve)
    sol = solve_ivp(duffing_rhs, (0.0, T), np.array(x0, dtype=float), t_eval=t_eval,
                    args=(params["delta"], params["alpha"], params["beta"],
                          params["gamma"], params["omega"]), rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(sol.message)
    trajectory = sol.y.T[::substep].astype(np.float32)
    time = sol.t[::substep].astype(np.float32)
    return trajectory, time, float(time[1] - time[0])

def make_delayed_state(x, num_delays=10, max_delay_steps=40):
    n_time, n_state = x.shape
    delays = np.linspace(0, max_delay_steps, num_delays).astype(int)
    delayed = np.zeros((n_time, n_state * num_delays), dtype=np.float32)
    for i, delay in enumerate(delays):
        if delay == 0:
            delayed[:, n_state * i:n_state * (i + 1)] = x
        else:
            delayed[:delay, n_state * i:n_state * (i + 1)] = x[0]
            delayed[delay:, n_state * i:n_state * (i + 1)] = x[:-delay]
    return delayed

def generate_parametric_duffing_dataset(regimes, parameter_name="gamma", T=200.0,
                                        dt_solve=0.002, substep=20, num_delays=10,
                                        max_delay_steps=40, x0=(0.1, 0.0), delta=0.2,
                                        alpha=-1.0, beta=1.0, gamma=0.3, omega=1.2):
    trajectories = []
    time = dt_data = None
    for mu in regimes:
        x, time, dt_data = generate_duffing_trajectory(
            mu, parameter_name, T, dt_solve, substep, x0, delta, alpha, beta, gamma, omega)
        trajectories.append(make_delayed_state(x, num_delays, max_delay_steps))
    return (np.stack(trajectories).astype(np.float32),
            np.array(regimes, dtype=np.float32), time, dt_data)