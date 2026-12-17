import pendulum_model as model
import numpy as np

def saturation(s):
    if (s != 0):
        return 1*np.sign(s)
    else:
        return 0
    
class PendulumControllers:
    def __init__(self, pendulumModel : model.Pendulum):
            self.m = pendulumModel.m
            self.b = pendulumModel.b
            self.L = pendulumModel.L
            self.f_x_u = pendulumModel.f_x_u
            self.phi = 1.0 # initial guess

    def sliding_mode_controller(
            self, state, state_d, lam, eta, h,
            acceleration_d=0.0,
        ):
        theta, omega = state
        theta_d, omega_d = state_d
        torque_disturbance_max = 10

        error = theta - theta_d
        error_dot = omega - omega_d
        s = error_dot + lam * error
        v = acceleration_d - lam * error_dot

        # Valid for actual m, b, L in [1, 2]
        # and nominal m = b = L = 1.5.
        Q = (
            (9.81 * 14 / 27) * abs(np.sin(theta))
            + (4 / 27) * abs(omega)
            + (37 / 27) * abs(v)
        )

        Q += torque_disturbance_max / 3.375

        rho_min = 3.375 / 8.0
        rho_max = 3.375

        k = lam * self.phi

        #self.intergral_s = ki*(self.intergral_s + np.clip(s / phi, -1.0, 1.0) * h)

        f_hat = self.f_x_u(state, 0.0)[1]
        torque = self.m * self.L**2 * (
            #-f_hat + v - k * np.clip(s / self.phi, -1.0, 1.0) #- self.intergral_s 
            -f_hat + v - k * saturation(s)
        )

        phi_dot = eta + max(
            rho_min * (Q - k),
            rho_max * (Q - k),
        )

        self.phi = self.phi + h * phi_dot
        return torque