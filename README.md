# Simple Control Playground

A small project for learning, implementing, and testing controllers on a nonlinear pendulum model.

The simulation includes uncertain plant parameters and an external torque disturbance applied after 5 seconds.
## Pendulum Model

The plant is a point mass attached to a massless rigid rod, with viscous damping and an applied torque:

With $x=[\theta,\dot\theta]^\top$,

$$
\ddot\theta=
\underbrace{
-\frac{g}{L}\sin\theta
-\frac{b}{mL^2}\dot\theta
}_{f(x)}
+
\underbrace{\frac{1}{mL^2}}_{g_u(x)}
\left(
\underbrace{u}_{\text{control torque}}
+
\underbrace{\tau_d}_{\text{disturbance torque}}
\right).
$$

Here:

- $\theta$: angle measured from the downward vertical [rad].
- $m$: pendulum mass [kg].
- $L$: rod length [m].
- $b$: viscous damping coefficient [N·m·s/rad].
- $u$: commanded torque [N·m].
- $\tau_d$: external disturbance torque [N·m].
- $g=9.81\ \mathrm{m/s^2}$: gravitational acceleration.

The dynamics are integrated using fourth-order Runge–Kutta (RK4), holding the applied torque constant during each integration step.

## Controllers Implemented

### Sliding Mode Controller

The controller is designed to account for:

- Bounded parameter uncertainty:
  $1 \leq m \leq 2$ kg,
  $1 \leq L \leq 2$ m, and
  $1 \leq b \leq 2$ N·m·s/rad.
- Bounded external torque disturbance:
  $|\tau_d| \leq 10$ N·m.

The gain calculation accounts for uncertainty in both the model parameters and the torque-to-acceleration gain and for a bounded unknown disturbance torque.

#### Sign-based correction

The correction $-k\,\operatorname{sign}(s)$ uses a gain chosen to overcome the bounded uncertainty and disturbance, with a positive reaching margin.

<img src="giffs/pendulum_simulation_smc.gif" alt="Pendulum controlled using sign-based sliding mode control" width="600"/>

*Figure 1: Sign-based sliding mode control. Ideal continuous-time theory guarantees finite-time reaching of the sliding surface under the design assumptions; sampling can produce chattering around it.*

#### Saturation-based correction

The correction $-k\,\operatorname{sat}(s/\phi)$ introduces a boundary layer around the sliding surface. Its time-varying thickness and gain are designed to maintain containment while fixing the nominal proportional gain inside the layer:

$$
\frac{k(t)}{\phi(t)}=\lambda.
$$

This smooths the correction near the surface but permits a residual tracking error. With uncertain input effectiveness, the actual correction coefficient is $\rho\lambda$, where $\rho=g/\hat g$.

<img src="giffs/pendulum_simulation_smc_withPhi.gif" alt="Pendulum controlled using saturation-based sliding mode control" width="600"/>

*Figure 2: Saturation-based control with a time-varying boundary layer. The plots show tracking, control torque, and whether the sliding variable remains within $\pm\phi(t)$.*