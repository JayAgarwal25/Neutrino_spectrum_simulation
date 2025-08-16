import numpy as np
import matplotlib.pyplot as plt

# Constants
M_mu = 105.66  # Mass of muon in MeV/c^2 (for Emax)
E_max = M_mu / 2  # Given maximum neutrino energy
NORM_CONST = E_max
beta_values = [0.01, 0.1, 0.9, 0.99]  # Given beta values

num_samples = 1000000  # Number of Monte Carlo samples

#normal PDF
def g(x, mu, sigma):
    return 1/np.sqrt(2*np.pi)/sigma * np.exp(-0.5*((x-mu)/sigma)**2)

# Define the target distribution 
def f(E):
    if 0 <= E <= E_max:
        return (12 * (E/E_max)**2) * (1 - (E / E_max)) 
    else:
        return 0

def rejection_sampling(plot=False):
    x_vals = np.arange(0,E_max,.1)
    f_vals = [f(x) for x in x_vals]
    g_vals = g(x_vals, 30,7)
    M = 1000

    samples = []
    N = num_samples
    for _ in range(N):
        #get a candidate from uniform distribution
        candidate = np.random.normal(30, 7)
        
        #calculate probabailty of accepting this sample
        prob_accept = f(candidate) / (M*g(candidate, 30, 7))
        
        #accept sample with this probability
        if np.random.random() < prob_accept:
            samples.append(candidate)

    print("Num Samples Collected: %s"%len(samples))
    print("Efficiency: %s"%round(len(samples) / N, 3))

    if plot:
        plt.figure(figsize=(10,4))
        plt.plot(x_vals, [f/NORM_CONST for f in f_vals])
        plt.hist(samples, bins=200, density=True)
        #plt.plot(x_vals, M*g_vals)
        plt.xlabel('E', fontsize=12)
        plt.ylabel('φ(E)', fontsize=12)
        #plt.legend(['f(x)', 'Mg(x)'], fontsize=20)
        plt.title("Rejection Sampling")
        plt.show()

    return samples

rejection_sampling(plot=True)