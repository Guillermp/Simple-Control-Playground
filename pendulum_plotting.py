import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.animation import FuncAnimation, PillowWriter


def animate_pendulum(t_all, states_all, phi_all, L_all, u_all,
                     state_d, lam, *, fps=50, playback_speed=4,
                     gif_path=None, show=True):
    """Animate recorded data; optionally save a GIF. Returns (figure, animation).

    State, phi and length arrays have N+1 samples; torque has N samples.
    The time grid must be uniformly spaced. Reference state is constant.
    """
    t_all = np.asarray(t_all, dtype=float)
    states_all = np.asarray(states_all, dtype=float)
    phi_all = np.asarray(phi_all, dtype=float)
    L_all = np.asarray(L_all, dtype=float)
    u_all = np.asarray(u_all, dtype=float)
    state_d = np.asarray(state_d, dtype=float)
    n_steps = len(t_all) - 1
    if n_steps < 1:
        raise ValueError("At least two time samples are required.")
    if (states_all.shape != (n_steps + 1, 2)
            or phi_all.shape != (n_steps + 1,)
            or L_all.shape != (n_steps + 1,)
            or u_all.shape != (n_steps,)
            or state_d.shape != (2,)):
        raise ValueError("Recorded arrays have inconsistent shapes.")
    h = t_all[1] - t_all[0]
    if not np.isfinite(t_all).all() or h <= 0 or not np.allclose(np.diff(t_all), h):
        raise ValueError("Time must be finite, increasing and uniformly spaced.")
    if fps <= 0 or not isinstance(playback_speed, int) or playback_speed < 1:
        raise ValueError("fps must be positive; playback_speed must be a positive integer.")
    steps_per_frame = max(1, round(1 / (fps * h)))
    frame_dt = steps_per_frame * h
    if not all(
        np.isfinite(values).all()
        for values in (states_all, phi_all, u_all, L_all)
    ):
        raise ValueError("Simulation produced non-finite values.")

    if np.any(phi_all <= 0):
        raise ValueError("Boundary-layer thickness phi must stay positive.")

    s_all = (
        states_all[:, 1] - state_d[1]
        + lam * (states_all[:, 0] - state_d[0])
    )

    margin_all = phi_all - np.abs(s_all)
    inside_all = margin_all >= -1e-8

    entries = np.flatnonzero(inside_all)

    if entries.size:
        first = entries[0]
        exits = np.flatnonzero(~inside_all[first:])
        print(f"First recorded entry: t = {t_all[first]:.4f} s")

        if exits.size:
            print(
                f"Left layer at t = "
                f"{t_all[first + exits[0]]:.4f} s"
            )
        else:
            print("Stayed inside at every recorded step after entry.")
    else:
        print("No boundary-layer entry recorded.")

    # Frame-rate data for animation.
    frame_indices = np.arange(0, n_steps + 1, steps_per_frame)
    if frame_indices[-1] != n_steps:
        frame_indices = np.append(frame_indices, n_steps)
    t = t_all[frame_indices]
    states = states_all[frame_indices]
    L_frames = L_all[frame_indices]

    theta = states[:, 0]
    angle_deg = np.rad2deg(theta)

    bob_x = L_frames * np.sin(theta)
    bob_y = -L_frames * np.cos(theta)

    error = states[:, 0] - state_d[0]
    error_dot = states[:, 1] - state_d[1]
    s_values = s_all[frame_indices]

    # Repeat the final torque to draw the final holding interval.
    u_plot = np.append(u_all, u_all[-1])

    # ------------------------------------------------------------------
    # Figure styling
    # ------------------------------------------------------------------
    rocket = sns.color_palette("rocket", as_cmap=True)

    bg = rocket(0.02)
    panel = rocket(0.08)
    accent = rocket(0.65)
    text = rocket(0.98)
    bounds_color = rocket(0.88)
    outside_color = rocket(0.45)
    border_color = rocket(0.25)

    fig = plt.figure(figsize=(14, 12), layout="constrained")
    gs = fig.add_gridspec(3, 2)

    ax = fig.add_subplot(gs[0, 0])
    history = fig.add_subplot(gs[0, 1])
    phase = fig.add_subplot(gs[1, 0])
    boundary = fig.add_subplot(gs[1, 1])
    control = fig.add_subplot(gs[2, :])

    fig.patch.set_facecolor(bg)

    for a in (ax, history, phase, boundary, control):
        a.set_facecolor(panel)
        a.tick_params(colors=text)
        a.title.set_color(text)
        a.xaxis.label.set_color(text)
        a.yaxis.label.set_color(text)

        for spine in a.spines.values():
            spine.set_color(border_color)


    def style_legend(axis, **kwargs):
        axis.legend(
            facecolor=panel,
            edgecolor=border_color,
            labelcolor=text,
            **kwargs,
        )


    # ------------------------------------------------------------------
    # Pendulum panel
    # ------------------------------------------------------------------
    L_max = np.max(L_all)

    ax.set_aspect("equal")
    ax.set_xlim(-1.3 * L_max, 1.3 * L_max)
    ax.set_ylim(-1.3 * L_max, 1.3 * L_max)
    ax.set_title("Controlled pendulum", pad=15)
    ax.set_xticks([])
    ax.set_yticks([])

    target_rod, = ax.plot(
        [], [], "--",
        color=bounds_color, alpha=0.6, linewidth=2,
    )
    target_bob, = ax.plot(
        [], [], "o",
        markerfacecolor="none",
        markeredgecolor=bounds_color,
        markersize=18,
    )

    ax.plot(0, 0, "o", color=text, markersize=7, zorder=5)

    trail, = ax.plot([], [], color=accent, alpha=0.25, linewidth=2)
    rod, = ax.plot([], [], color=text, linewidth=3)
    bob, = ax.plot(
        [], [], "o",
        color=accent,
        markersize=20,
        markeredgecolor=text,
        markeredgewidth=1.5,
    )

    clock = ax.text(
        0.05, 0.92, "",
        transform=ax.transAxes,
        color=text,
        fontsize=12,
    )

    # ------------------------------------------------------------------
    # Angle-history panel
    # ------------------------------------------------------------------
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
        target_deg,
        color=bounds_color,
        linestyle="--",
        linewidth=1.5,
        label="Desired angle",
    )

    curve, = history.plot([], [], color=accent, linewidth=2)
    dot, = history.plot([], [], "o", color=text, markersize=5)
    cursor = history.axvline(0, color=text, alpha=0.25)

    style_legend(history)

    # ------------------------------------------------------------------
    # Phase portrait
    # ------------------------------------------------------------------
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
        "--", color=bounds_color, linewidth=2,
        label=r"Surface: $s=0$",
    )
    phase.plot(
        e_line, s_values[0] - lam * e_line,
        ":", color=rocket(0.55), linewidth=1.5,
        label=r"Initial level: $s=s(0)$",
    )
    phase.plot(
        error[0], error_dot[0],
        "o", color=outside_color, markersize=6, label="Start",
    )
    phase.plot(
        0, 0, "*",
        color=bounds_color, markersize=13, label="Target",
    )

    phase_curve, = phase.plot([], [], color=accent, linewidth=2)
    phase_dot, = phase.plot([], [], "o", color=text, markersize=6)

    s_label = phase.text(
        0.04, 0.05, "",
        transform=phase.transAxes,
        color=text,
        fontsize=11,
    )

    style_legend(phase, loc="upper right")

    # ------------------------------------------------------------------
    # Sliding variable and boundary layer
    # ------------------------------------------------------------------
    boundary.set_title("Sliding variable and boundary layer", pad=15)
    boundary.set_xlabel("Time [s]")
    boundary.set_ylabel(r"$s$, $\phi$ [rad/s]")
    boundary.set_xlim(0, t_all[-1])

    bound = 1.15 * max(
        np.max(np.abs(s_all)),
        np.max(phi_all),
        0.1,
    )
    boundary.set_ylim(-bound, bound)
    boundary.grid(alpha=0.12, color=text)
    boundary.axhline(0, color=text, alpha=0.2, linewidth=1)

    boundary.fill_between(
        t_all, -phi_all, phi_all,
        color=bounds_color, alpha=0.10,
    )
    boundary.plot(
        t_all, phi_all,
        "--", color=bounds_color, label=r"$+\phi(t)$",
    )
    boundary.plot(
        t_all, -phi_all,
        "--", color=bounds_color, label=r"$-\phi(t)$",
    )

    s_curve, = boundary.plot(
        [], [], color=accent, linewidth=2, label=r"$s(t)$"
    )
    s_dot, = boundary.plot(
        [], [], "o", color=accent, markersize=6
    )
    boundary_cursor = boundary.axvline(
        0, color=text, alpha=0.3
    )

    boundary_status = boundary.text(
        0.03, 0.04, "",
        transform=boundary.transAxes,
        color=text,
        bbox=dict(facecolor=panel, edgecolor="none", alpha=0.85),
    )

    style_legend(boundary, loc="upper right")

    # ------------------------------------------------------------------
    # Applied input torque
    # ------------------------------------------------------------------
    control.set_title("Applied control torque", pad=15)
    control.set_xlabel("Time [s]")
    control.set_ylabel("Torque [N·m]")
    control.set_xlim(0, t_all[-1])
    control.grid(alpha=0.12, color=text)
    control.axhline(0, color=text, alpha=0.2, linewidth=1)

    u_min = min(0.0, u_all.min())
    u_max = max(0.0, u_all.max())
    u_pad = max(0.1, 0.1 * (u_max - u_min))
    control.set_ylim(u_min - u_pad, u_max + u_pad)

    u_curve, = control.step(
        [], [], where="post",
        color=accent, linewidth=1.5, label=r"$u(t)$",
    )
    u_dot, = control.plot(
        [], [], "o", color=text, markersize=5
    )
    u_cursor = control.axvline(0, color=text, alpha=0.3)

    u_label = control.text(
        0.02, 0.9, "",
        transform=control.transAxes,
        color=text,
        bbox=dict(facecolor=panel, edgecolor="none", alpha=0.85),
    )

    style_legend(control, loc="upper right")

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------
    def update(i):
        start = max(0, i - fps)
        j = frame_indices[i]

        trail.set_data(
            bob_x[start:i + 1],
            bob_y[start:i + 1],
        )
        rod.set_data([0, bob_x[i]], [0, bob_y[i]])
        bob.set_data([bob_x[i]], [bob_y[i]])

        target_x = L_frames[i] * np.sin(state_d[0])
        target_y = -L_frames[i] * np.cos(state_d[0])
        target_rod.set_data([0, target_x], [0, target_y])
        target_bob.set_data([target_x], [target_y])

        clock.set_text(
            f"t = {t[i]:.2f} s    L = {L_frames[i]:.2f} m"
        )

        curve.set_data(t[:i + 1], angle_deg[:i + 1])
        dot.set_data([t[i]], [angle_deg[i]])
        cursor.set_xdata([t[i], t[i]])

        phase_curve.set_data(error[:i + 1], error_dot[:i + 1])
        phase_dot.set_data([error[i]], [error_dot[i]])
        s_label.set_text(f"s = {s_values[i]:.3f} rad/s")

        s_curve.set_data(t_all[:j + 1], s_all[:j + 1])
        s_dot.set_data([t_all[j]], [s_all[j]])
        s_dot.set_color(accent if inside_all[j] else outside_color)
        boundary_cursor.set_xdata([t_all[j], t_all[j]])

        status = "INSIDE" if inside_all[j] else "OUTSIDE"
        boundary_status.set_text(
            f"{status}  |s| = {abs(s_all[j]):.3f}, "
            f"phi = {phi_all[j]:.3f}\n"
            f"Margin phi - |s| = {margin_all[j]:+.3f} rad/s"
        )

        u_curve.set_data(t_all[:j + 1], u_plot[:j + 1])
        u_dot.set_data([t_all[j]], [u_plot[j]])
        u_cursor.set_xdata([t_all[j], t_all[j]])
        u_label.set_text(f"u = {u_plot[j]:.2f} N·m")

        return (
            trail, rod, bob, target_rod, target_bob, clock,
            curve, dot, cursor,
            phase_curve, phase_dot, s_label,
            s_curve, s_dot, boundary_cursor, boundary_status,
            u_curve, u_dot, u_cursor, u_label,
        )


    animation_frames = list(range(0, len(t), playback_speed))
    if animation_frames[-1] != len(t) - 1:
        animation_frames.append(len(t) - 1)

    ani = FuncAnimation(
        fig,
        update,
        frames=animation_frames,
        interval=1000 * frame_dt,
        blit=True,
        repeat=False,
    )


    if gif_path is not None:
        gif_path = Path(gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)

        def progress(frame, total):
            if frame % 10 == 0 or frame == total - 1:
                print(f"Rendering GIF: {frame + 1}/{total}", flush=True)

        ani.save(str(gif_path), writer=PillowWriter(fps=1 / frame_dt),
                 dpi=60, progress_callback=progress)
        print(f"Saved GIF: {gif_path.resolve()}", flush=True)

    if show:
        plt.show()
    return fig, ani
