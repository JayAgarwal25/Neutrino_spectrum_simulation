import numpy as np
import matplotlib.pyplot as plt

# Constants
M_mu = 105.66  # Mass of muon in MeV/c^2 (for Emax)
E_max = M_mu / 2  # Given maximum neutrino energy
beta_values = [0.01, 0.1, 0.9, 0.99]  # Given beta values
NORM_CONST = E_max
N = 100000  # Number of Monte Carlo samples
delta = 0.2  # Step size for the proposal distribution
burn_in = 1000  # Burn-in period

# Define the target distribution 
def f(E):
    if 0 <= E <= E_max:
        return (12 * (E/E_max)**2) * (1 - (E / E_max)) 
    else:
        return 0

def metropolis_hastings(plot=False):
    x_vals = np.arange(0,E_max,.1)
    f_vals = [f(x) for x in x_vals]
    start=np.random.uniform(0, E_max)
    samples = [start]
    num_accept = 0
    for _ in range(N):
        #sample candidate from normal distribution
        candidate = np.random.normal(samples[-1], 7)
        
        #calculate probability of accepting this candidate
        prob = min(1, f(candidate) / f(samples[-1]))
        
        #accept with the calculated probability
        if np.random.random() < prob:
            samples.append(candidate)
            num_accept += 1
            
        #otherwise report current sample again
        else:
            samples.append(samples[-1])

    burn_in = 1000
    retained_samples = samples[burn_in+1:]

    print("Num Samples Collected: %s"%len(samples))
    print("Efficiency: %s"%round(len(samples) / N, 3))
    print("Fraction Acceptances: %s"%(num_accept / N))

    if plot:
        plt.figure(figsize=(10,4))
        plt.hist(retained_samples, bins=200, density=True)
        plt.xlabel('E', fontsize=12)
        plt.ylabel('φ(E)', fontsize=12)
        plt.plot(x_vals, [f/NORM_CONST for f in f_vals], linewidth=3)
        plt.xlim(0,E_max)
        plt.title("Metropolis Hastings Sampling")
        plt.show()
    
    return retained_samples

metropolis_hastings(plot=True)