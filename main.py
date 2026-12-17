import numpy as np
import pendulum_model as model
import Controllers as controller
from pendulum_plotting import animate_pendulum


def main():
    # ------------------------------------------------------------------
    # Simulation settings
    # ------------------------------------------------------------------
    plant = model.Pendulum(
        x0=(np.deg2rad(70), 5.0),
        m=np.random.uniform(1, 2),
        b=np.random.uniform(1, 2),
        L=1.0,
    )

    model_plant = model.Pendulum(
        x0=(np.deg2rad(70), 5.0),
        m=1.5,
        b=1.5,
        L=1.5,
    )

    ctrler = controller.PendulumControllers(model_plant)

    lam = 5.0
    eta = 1.0
    state_d = np.array([np.deg2rad(90), 0.0])

    h = 0.001
    duration = 20.0
    n_steps = round(duration / h)

    # ------------------------------------------------------------------
    # Simulate and record every integration step
    # ------------------------------------------------------------------
    t_all = np.arange(n_steps + 1) * h
    states_all = np.empty((n_steps + 1, 2))
    phi_all = np.empty(n_steps + 1)
    L_all = np.empty(n_steps + 1)
    u_all = np.empty(n_steps)

    states_all[0] = plant.state.copy()
    phi_all[0] = float(ctrler.phi)
    L_all[0] = plant.L

    for j in range(n_steps):

        # The controller advances ctrler.phi by h.
        u = ctrler.sliding_mode_controller(
            plant.state, state_d, lam, eta, h
        )

        disturbance = 10.0 if t_all[j] >= 5 else 0.0

        u_all[j] = float(u)
        plant.step(u + disturbance, h=h)

        states_all[j + 1] = plant.state.copy()
        phi_all[j + 1] = float(ctrler.phi)
        L_all[j + 1] = plant.L

    fig, ani = animate_pendulum(
        t_all, states_all, phi_all, L_all, u_all,
        state_d, lam,
        fps=50,
        playback_speed=4,
        gif_path="giffs/pendulum_simulation.gif",  # Set to "giffs/pendulum_simulation.gif" to save.
    )


if __name__ == "__main__":
    main()