import numpy as np
import matplotlib.pyplot as plt

class Pendulum:
    def __init__(self, m=1.0, b=0.1, L=0.2, x0=(0.0, 0.0)):
        self.m = m
        self.b = b
        self.L = L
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

    def sliding_mode_controller(self,state, state_d,lam, k):
        acceleration_d = 0 # The acceleration of the desired trajectory
        theta = state[0]
        thetaDot = state[1]

        theta_d = state_d[0]
        thetaDot_d = state_d[1]

        error = theta - theta_d
        errorDot = thetaDot - thetaDot_d

        s= errorDot + lam*error
        phi=k/lam
        f_x = self.f_x_u(state, 0.0)[1]

        u_hat = -f_x + acceleration_d - lam*errorDot

        b_u = self.f_x_u(np.array([0.0,0.0],dtype=float), 1.0)[1]

        return 1/b_u*(u_hat - k*np.clip(s/phi,-1,1))



class SimulationEngine:
    def __init__(self, pendulum : Pendulum, N=1000, h = 0.01):
        self.pendulum = pendulum

    def simulate(self):
        for n in range(self.N):
            u = 0 # I should include the control law here
            self.pendulum.step(u,self.h)
