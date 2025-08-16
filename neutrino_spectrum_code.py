import numpy as np
import matplotlib.pyplot as plt

# Constants
M_mu = 105.66  # Mass of muon in MeV/c^2 (for Emax)
E_max = M_mu / 2  # Given maximum neutrino energy
NORM_CONST = E_max # Obtained after integrating the target distribution
beta_values = [0.01, 0.1, 0.9, 0.99]  # Given beta values
N = 100000  # Number of Monte Carlo samples
burn_in = 1000  # Burn-in period

# Define the target distribution 
def f(E):
    if 0 <= E <= E_max:
        return (12 * (E/E_max)**2) * (1 - (E / E_max)) 
    else:
        return 0

# Metropolis-Hastings sampling for E
def sample_energy(N,plot=False):           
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

    retained_samples = samples[burn_in+1:]

    if plot:
        print("Num Samples Collected: %s"%len(samples))
        print("Efficiency: %s"%round(len(samples) / N, 3))
        print("Fraction Acceptances: %s"%(num_accept / N))
        plt.figure(figsize=(10,4))
        plt.hist(retained_samples, bins=200, density=True)
        plt.xlabel('x', fontsize=20)
        plt.xlabel('Density', fontsize=20)
        plt.plot(x_vals, [f/NORM_CONST for f in f_vals], linewidth=3)
        plt.xlim(0,E_max)
        plt.show()
    
    return retained_samples

# Function to sample isotropic angles (theta in 3D)
def sample_theta(N,plot = False):
    
    N = N-burn_in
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
        plt.show()

    return theta1

#Calculate the gamma function given
def gamma_func(beta):
    return 1 / np.sqrt(1 - beta**2)

# Monte Carlo simulation
def simulate_lab_frame_spectrum(beta, N):
    
    # Relativistic factor
    gamma = gamma_func(beta)
    
    # Sample E and cos(theta)
    E = np.array(sample_energy(N))
    theta = sample_theta(N)

    #cos_theta = np.random.uniform(-1, 1, N-burn_in) # Uniform in [-1, 1]
    #Surprisingly the result is same when you just sample cos_theta ~ (0,1)
    
    # Transform to lab frame
    E_prime = gamma * E * (1 + beta * np.cos(theta)) 
    
    return E_prime

# Main computation and plotting for different beta values

plt.figure(figsize=(10, 6))
for beta in beta_values:
    E_prime_samples = simulate_lab_frame_spectrum(beta, N)
    hist, bins = np.histogram(E_prime_samples, bins=100, range=(0, E_max*10), density=True)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    plt.plot(bin_centers, hist, label=f"β = {beta}")

plt.title("Neutrino Energy Spectrum in Lab Frame")
plt.xlabel("E'(MeV)")
plt.ylabel("Probability Density")
plt.legend()
plt.show()
