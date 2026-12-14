import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pendulum_model as model

# Simulation settings.
plant = model.Pendulum(x0=(np.deg2rad(70), 5.0) , m= 1.0 + np.random.uniform(0,1), b= 1.0 + np.random.uniform(0,1), L= 1.0 + np.random.uniform(0,1)) # The real plant
model_plant = model.Pendulum(x0=(np.deg2rad(70), 5.0), m=1.5, b=1.5, L = 1.5) # The model of the plant

lam = 5.0
state_d = np.array([np.deg2rad(90), 0.0])

h = 0.001
duration = 8.0
fps = 50
steps_per_frame = round(1 / (fps * h))
frame_dt = steps_per_frame * h
t = np.arange(round(duration / frame_dt) + 1) * frame_dt

# Simulate: controller updates every h seconds.
states = np.empty((len(t), 2))
states[0] = plant.state.copy()

for i in range(1, len(t)):
    for _ in range(steps_per_frame):
        u = model_plant.sliding_mode_controller(plant.state, state_d, lam,42.5)
        plant.step(u, h=h)

    states[i] = plant.state.copy()

theta = states[:, 0]
angle_deg = np.rad2deg(theta)

bob_x = plant.L * np.sin(theta)
bob_y = -plant.L * np.cos(theta)

error = states[:, 0] - state_d[0]
error_dot = states[:, 1] - state_d[1]
s_values = error_dot + lam * error

# Figure styling.
bg = "#101827"
panel = "#182338"
accent = "#57d9c2"
text = "#e4eaf3"
yellow = "#ffcc66"

fig, (ax, history, phase) = plt.subplots(
    1, 3,
    figsize=(16, 5),
    gridspec_kw={"width_ratios": [1, 1.3, 1.3]},
    constrained_layout=True,
)
fig.patch.set_facecolor(bg)

for a in (ax, history, phase):
    a.set_facecolor(panel)
    a.tick_params(colors=text)
    a.title.set_color(text)
    a.xaxis.label.set_color(text)
    a.yaxis.label.set_color(text)

    for spine in a.spines.values():
        spine.set_color("#39465c")

# Pendulum panel.
L = plant.L

ax.set_aspect("equal")
ax.set_xlim(-1.3 * L, 1.3 * L)
ax.set_ylim(-1.3 * L, 1.3 * L)
ax.set_title("Controlled pendulum", pad=15)
ax.set_xticks([])
ax.set_yticks([])

# Desired orientation.
target_x = L * np.sin(state_d[0])
target_y = -L * np.cos(state_d[0])

ax.plot(
    [0, target_x], [0, target_y],
    "--", color=yellow, alpha=0.6, linewidth=2,
)
ax.plot(
    target_x, target_y,
    "o", markerfacecolor="none",
    markeredgecolor=yellow, markersize=18,
)
ax.plot(0, 0, "o", color=text, markersize=7, zorder=5)

trail, = ax.plot([], [], color=accent, alpha=0.25, linewidth=2)
rod, = ax.plot([], [], color=text, linewidth=3)
bob, = ax.plot(
    [], [], "o",
    color=accent, markersize=20,
    markeredgecolor="white", markeredgewidth=1.5,
)

clock = ax.text(
    0.05, 0.92, "",
    transform=ax.transAxes, color=text, fontsize=12,
)

# Angle-history panel.
target_deg = np.rad2deg(state_d[0])
angle_min = min(angle_deg.min(), target_deg)
angle_max = max(angle_deg.max(), target_deg)
angle_pad = max(10.0, 0.15 * (angle_max - angle_min))

history.set_title("Angular displacement", pad=15)
history.set_xlabel("Time [s]")
history.set_ylabel("Angle [°]")
history.set_xlim(0, t[-1])
history.set_ylim(angle_min - angle_pad, angle_max + angle_pad)
history.grid(alpha=0.12, color=text)

history.axhline(
    target_deg, color=yellow, linestyle="--",
    linewidth=1.5, label="Desired angle",
)

curve, = history.plot([], [], color=accent, linewidth=2)
dot, = history.plot([], [], "o", color="white", markersize=5)
cursor = history.axvline(0, color=text, alpha=0.25)

history.legend(
    facecolor=panel, edgecolor="#39465c", labelcolor=text,
)

# Phase portrait: angle error versus velocity error.
phase.set_title("Phase portrait", pad=15)
phase.set_xlabel(r"Angle error $\tilde{\theta}$ [rad]")
phase.set_ylabel(r"Velocity error $\dot{\tilde{\theta}}$ [rad/s]")
phase.grid(alpha=0.12, color=text)

e_min = min(error.min(), 0.0)
e_max = max(error.max(), 0.0)
e_pad = max(0.1, 0.15 * (e_max - e_min))
phase.set_xlim(e_min - e_pad, e_max + e_pad)

v_min = min(error_dot.min(), 0.0)
v_max = max(error_dot.max(), 0.0)
v_pad = max(0.5, 0.15 * (v_max - v_min))
phase.set_ylim(v_min - v_pad, v_max + v_pad)

e_line = np.linspace(*phase.get_xlim(), 300)

phase.plot(
    e_line, -lam * e_line,
    "--", color=yellow, linewidth=2,
    label=r"Surface: $s=0$",
)
phase.plot(
    e_line, s_values[0] - lam * e_line,
    ":", color="#a9b5ca", linewidth=1.5,
    label=r"Initial level: $s=s(0)$",
)
phase.plot(
    error[0], error_dot[0],
    "o", color="#ff8f87", markersize=6, label="Start",
)
phase.plot(
    0, 0, "*", color=yellow, markersize=13, label="Target",
)

phase_curve, = phase.plot([], [], color=accent, linewidth=2)
phase_dot, = phase.plot([], [], "o", color="white", markersize=6)

s_label = phase.text(
    0.04, 0.05, "",
    transform=phase.transAxes, color=text, fontsize=11,
)

phase.legend(
    loc="upper right",
    facecolor=panel, edgecolor="#39465c", labelcolor=text,
)

# Animation.
def update(i):
    start = max(0, i - fps)

    trail.set_data(bob_x[start:i + 1], bob_y[start:i + 1])
    rod.set_data([0, bob_x[i]], [0, bob_y[i]])
    bob.set_data([bob_x[i]], [bob_y[i]])
    clock.set_text(f"t = {t[i]:.2f} s")

    curve.set_data(t[:i + 1], angle_deg[:i + 1])
    dot.set_data([t[i]], [angle_deg[i]])
    cursor.set_xdata([t[i], t[i]])

    phase_curve.set_data(error[:i + 1], error_dot[:i + 1])
    phase_dot.set_data([error[i]], [error_dot[i]])
    s_label.set_text(f"s = {s_values[i]:.3f} rad/s")

    return (
        trail, rod, bob, clock,
        curve, dot, cursor,
        phase_curve, phase_dot, s_label,
    )


ani = FuncAnimation(
    fig,
    update,
    frames=len(t),
    interval=1000 * frame_dt,
    blit=True,
    repeat=False,
)

plt.show()