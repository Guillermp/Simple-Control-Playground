import numpy as np
import matplotlib.pyplot as plt

def saturation(s):
    if (s != 0):
        return 1*np.sign(s)
    else:
        return 0
    
class Pendulum:
    def __init__(self, m=1.0, b=0.1, L=0.2, x0=(0.0, 0.0)):
        self.m = m
        self.b = b
        self.L = L
        self.phi = 1.0
        self.state =  np.array(x0, dtype=float)

    def f_x_u(self, x, u):
        theta = x[0]
        thetaDot = x[1]
        acceleration = -9.81/self.L*np.sin(theta) - self.b/(self.m*self.L**2)*thetaDot + u / (self.m*self.L**2)
        return np.array([thetaDot, acceleration] , dtype=float)

    def step(self, u, h):

        k1 = self.f_x_u(self.state,u)
        k2 = self.f_x_u(self.state + h/2*k1, u)
        k3 = self.f_x_u(self.state + h/2*k2, u)
        k4 = self.f_x_u(self.state + h*k3, u)

        self.state = self.state + h/6*(k1 + 2*k2 + 2*k3 + k4)
        return self.state.copy()

    def sliding_mode_controller(
        self, state, state_d, lam, eta, h,
        acceleration_d=0.0,
    ):
        theta, omega = state
        theta_d, omega_d = state_d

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

        rho_min = 3.375 / 8.0
        rho_max = 3.375

        phi = self.phi
        k = lam * phi

        f_hat = self.f_x_u(state, 0.0)[1]
        torque = self.m * self.L**2 * (
            -f_hat + v - k * np.clip(s / phi, -1.0, 1.0)
            #-f_hat + v - k * saturation(s)
        )

        phi_dot = eta + max(
            rho_min * (Q - k),
            rho_max * (Q - k),
        )

        self.phi = phi + h * phi_dot
        return torque, s



class SimulationEngine:
    def __init__(self, pendulum : Pendulum, N=1000, h = 0.01):
        self.pendulum = pendulum

    def simulate(self):
        for n in range(self.N):
            u = 0 # I should include the control law here
            self.pendulum.step(u,self.h)
