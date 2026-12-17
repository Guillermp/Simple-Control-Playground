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


# class SimulationEngine:
#     def __init__(self, pendulum : Pendulum, N=1000, h = 0.01):
#         self.pendulum = pendulum

#     def simulate(self):
#         for n in range(self.N):
#             u = 0 # I should include the control law here
#             self.pendulum.step(u,self.h)
