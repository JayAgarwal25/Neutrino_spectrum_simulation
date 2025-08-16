import numpy as np
import matplotlib.pyplot as plt

def sample_theta(N,plot = False):
 
    u = np.random.uniform(0, 1, N)
    theta1 = np.arccos(1-2*u)
    theta2 = np.random.uniform(0,2*np.pi,N)

    x = np.sin(theta1)*np.cos(theta2)
    y = np.sin(theta1)*np.sin(theta2)
    z = np.cos(theta1)

    if plot:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x, y, z)
        plt.title("Uniformly distributed Points on a sphere")
        plt.show()

    return theta1

sample_theta(1000,plot = True)