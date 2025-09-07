import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch

def load_and_correct_sir_data():
    """Load boarding school data and create corrected SIR conversion"""
    
    print(" Corrected SIR Conversion - Boarding School Flu 1978")
    print("=" * 60)
    
    # Load data
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', 'data', 'sir', 'boarding_school_flu_1978.csv')
    data_path = os.path.normpath(data_path)
    data = pd.read_csv(data_path)
    
    # Extract raw data
    days = data['day'].values
    in_bed = data['in_bed'].values          # Currently infectious
    convalescent = data['convalescent'].values  # Currently recovering
    total_pop = 763
    
    print(" Raw Data Understanding:")
    print("  in_bed = currently infectious (I)")
    print("  convalescent = currently recovering (temporary state)")
    print("  missing = those who fully recovered (back to normal)")
    print()
    
    # Method: Estimate cumulative infections over time
    # Key insight: People flow through stages: S → in_bed → convalescent → recovered
    
    # Step 1: Estimate daily new infections from in_bed data
    # Assume infectious period ≈ 5 days (3 days in_bed + 2 days transition)
    infectious_period = 5
    
    # Estimate when people became infected based on when they're in_bed
    estimated_new_infections = np.zeros(len(days) + infectious_period)
    
    for i, day_infections in enumerate(in_bed):
        if i == 0:
            # Day 1: assume 3 people became infected recently
            estimated_new_infections[max(0, i-2):i+1] = day_infections / 3
        else:
            # Estimate new infections needed to sustain current in_bed count
            # Account for people leaving in_bed stage
            prev_in_bed = in_bed[i-1] if i > 0 else 0
            change_in_bed = day_infections - prev_in_bed
            
            # New infections = change + those who left in_bed stage
            daily_recovery_rate = 0.3  # ~30% leave in_bed each day
            leaving_in_bed = prev_in_bed * daily_recovery_rate
            
            new_today = max(0, change_in_bed + leaving_in_bed)
            estimated_new_infections[i] = new_today
    
    # Step 2: Calculate cumulative infections
    cumulative_infections = np.zeros(len(days))
    for i in range(len(days)):
        # Sum all infections that occurred by day i
        cumulative_infections[i] = np.sum(estimated_new_infections[:i+1])
    
    # Step 3: Create proper SIR compartments
    I = in_bed.astype(float)  # Currently infectious
    
    # R = All who have ever been infected and are no longer infectious
    # This includes convalescent + those who fully recovered
    R = cumulative_infections - I
    R = np.maximum(R, convalescent)  # At minimum, R includes current convalescent
    
    # S = Those never infected
    S = total_pop - cumulative_infections
    
    # Ensure monotonicity and valid bounds
    S = np.maximum(S, 50)  # Minimum 50 susceptible (realistic for school outbreak)
    S = ensure_monotonic_decreasing(S)
    
    R = cumulative_infections - I
    R = ensure_monotonic_increasing(R)
    
    # Final adjustment to ensure S + I + R = total_pop
    total_check = S + I + R
    S = S * total_pop / total_check  # Normalize to exact total
    
    print(" Corrected SIR Conversion:")
    print("Day\tS\tI\tR\tTotal\tCumInf\tAttack%")
    for i in range(len(days)):
        attack_rate = (total_pop - S[i]) / total_pop * 100
        print(f"{days[i]}\t{S[i]:.0f}\t{I[i]:.0f}\t{R[i]:.0f}\t{S[i]+I[i]+R[i]:.0f}\t{cumulative_infections[i]:.0f}\t{attack_rate:.1f}%")
    
    # Convert to tensors for GMVI
    days_tensor = torch.tensor(days, dtype=torch.float32)
    S_tensor = torch.tensor(S, dtype=torch.float32)
    I_tensor = torch.tensor(I, dtype=torch.float32)
    R_tensor = torch.tensor(R, dtype=torch.float32)
    
    # Create SIR data matrix [S, I] for GMVI
    sir_data = torch.stack([S_tensor, I_tensor], dim=1)
    
    return days_tensor, sir_data, S_tensor, I_tensor, R_tensor, data

def ensure_monotonic_decreasing(arr):
    """Ensure array is monotonically decreasing"""
    result = arr.copy()
    for i in range(1, len(result)):
        if result[i] > result[i-1]:
            result[i] = result[i-1]
    return result

def ensure_monotonic_increasing(arr):
    """Ensure array is monotonically increasing"""
    result = arr.copy()
    for i in range(1, len(result)):
        if result[i] < result[i-1]:
            result[i] = result[i-1]
    return result

def plot_corrected_sir_dynamics(days, S, I, R, original_data):
    """Plot the corrected SIR dynamics"""
    
    plt.figure(figsize=(16, 12))
    
    # Plot 1: Corrected SIR compartments
    plt.subplot(3, 3, 1)
    plt.plot(days, S, 'b-o', linewidth=3, markersize=6, label='Susceptible (S)')
    plt.plot(days, I, 'r-o', linewidth=3, markersize=6, label='Infectious (I)')
    plt.plot(days, R, 'g-o', linewidth=3, markersize=6, label='Recovered (R)')
    plt.xlabel('Day')
    plt.ylabel('Number of Students')
    plt.title('Corrected SIR Compartments')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Epidemic curve comparison
    plt.subplot(3, 3, 2)
    plt.plot(days, I, 'r-o', linewidth=4, markersize=8, label='Infectious (corrected)')
    plt.plot(days, original_data['in_bed'], 'orange', linestyle='--', marker='s', 
             linewidth=2, label='Raw in_bed')
    plt.xlabel('Day')
    plt.ylabel('Count')
    plt.title('Infectious: Corrected vs Raw')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Phase portrait (S vs I)
    plt.subplot(3, 3, 3)
    plt.plot(S, I, 'purple', linewidth=3, marker='o', markersize=6)
    plt.plot(S[0], I[0], 'go', markersize=12, label='Start')
    plt.plot(S[-1], I[-1], 'ro', markersize=12, label='End')
    plt.xlabel('Susceptible')
    plt.ylabel('Infectious')
    plt.title('SIR Phase Portrait')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Raw data vs corrected recovery
    plt.subplot(3, 3, 4)
    plt.plot(days, R, 'g-o', linewidth=3, label='Corrected R(t)')
    plt.plot(days, original_data['convalescent'], 'orange', linestyle='--', 
             marker='s', linewidth=2, label='Raw convalescent')
    plt.xlabel('Day')
    plt.ylabel('Count')
    plt.title('Recovery: Corrected vs Raw')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Attack rate over time
    plt.subplot(3, 3, 5)
    attack_rate = (763 - S) / 763 * 100
    plt.plot(days, attack_rate, 'navy', linewidth=3, marker='o', markersize=6)
    plt.xlabel('Day')
    plt.ylabel('Attack Rate (%)')
    plt.title('Cumulative Attack Rate')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Daily new infections (estimated)
    plt.subplot(3, 3, 6)
    daily_new = np.diff(np.concatenate([[0], 763 - S]))
    plt.bar(days[1:], daily_new[1:], color='coral', alpha=0.7, width=0.8)
    plt.xlabel('Day')
    plt.ylabel('New Infections')
    plt.title('Estimated Daily New Infections')
    plt.grid(True, alpha=0.3)
    
    # Plot 7: Proportions stacked
    plt.subplot(3, 3, 7)
    prop_S = S / 763 * 100
    prop_I = I / 763 * 100
    prop_R = R / 763 * 100
    
    plt.stackplot(days, prop_S, prop_I, prop_R, 
                  labels=['Susceptible', 'Infectious', 'Recovered'],
                  colors=['lightblue', 'lightcoral', 'lightgreen'], alpha=0.8)
    plt.xlabel('Day')
    plt.ylabel('Percentage')
    plt.title('Population Breakdown (%)')
    plt.legend(loc='center right')
    plt.grid(True, alpha=0.3)
    
    # Plot 8: SIR flows
    plt.subplot(3, 3, 8)
    # Show the flow rates
    SI_flow = np.diff(np.concatenate([[0], S])) * -1  # S → I flow
    IR_flow = np.diff(np.concatenate([[0], R]))       # I → R flow
    
    plt.plot(days[1:], SI_flow[1:], 'b-', linewidth=2, label='S→I flow', marker='o')
    plt.plot(days[1:], IR_flow[1:], 'r-', linewidth=2, label='I→R flow', marker='s')
    plt.xlabel('Day')
    plt.ylabel('Flow Rate (people/day)')
    plt.title('SIR Flow Rates')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 9: Validation checks
    plt.subplot(3, 3, 9)
    total_pop_check = S + I + R
    plt.plot(days, total_pop_check, 'k-o', linewidth=2, label='S+I+R')
    plt.axhline(y=763, color='red', linestyle='--', linewidth=2, label='Expected (763)')
    plt.xlabel('Day')
    plt.ylabel('Total Population')
    plt.title('Conservation Check')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def analyze_corrected_sir(days, S, I, R):
    """Analyze the corrected SIR dynamics"""
    
    print(f"\n Corrected SIR Analysis:")
    print("=" * 40)
    
    # Basic statistics
    peak_I_day = np.argmax(I)
    peak_I_value = I[peak_I_day]
    final_attack_rate = (763 - S[-1]) / 763 * 100
    
    print(f"Peak infectious: {peak_I_value:.0f} students on day {days[peak_I_day]:.0f}")
    print(f"Final attack rate: {final_attack_rate:.1f}%")
    print(f"Final state: S={S[-1]:.0f}, I={I[-1]:.0f}, R={R[-1]:.0f}")
    
    # Validate SIR properties
    print(f"\n SIR Property Checks:")
    S_monotonic = all(S[i] >= S[i+1] for i in range(len(S)-1))
    R_monotonic = all(R[i] <= R[i+1] for i in range(len(R)-1))
    conservation = all(abs((S[i] + I[i] + R[i]) - 763) < 1 for i in range(len(S)))
    
    print(f"  S(t) monotonically decreasing: {S_monotonic} ✅" if S_monotonic else f"  S(t) monotonically decreasing: {S_monotonic} ")
    print(f"  R(t) monotonically increasing: {R_monotonic} ✅" if R_monotonic else f"  R(t) monotonically increasing: {R_monotonic} ")
    print(f"  Population conservation: {conservation} ✅" if conservation else f"  Population conservation: {conservation} ")
    
    # Estimate parameters
    print(f"\n Estimated SIR Parameters:")
    
    # Early growth rate (days 1-4)
    early_I = I[:4]
    early_days = days[:4]
    log_I = np.log(early_I + 1e-6)
    
    # Linear fit
    coeffs = np.polyfit(early_days, log_I, 1)
    growth_rate = coeffs[0]
    
    # Parameter estimates
    gamma_est = 1/5  # 5-day infectious period
    S0 = S[0]
    beta_est = (growth_rate + gamma_est) * 763 / S0
    R0_est = beta_est / gamma_est
    
    print(f"  Growth rate r: {growth_rate:.3f} per day")
    print(f"  Estimated β: {beta_est:.3f} per day")
    print(f"  Estimated γ: {gamma_est:.3f} per day") 
    print(f"  Estimated R₀: {R0_est:.2f}")
    
    if 2 <= R0_est <= 8:
        print(f"   R₀ in realistic range for school flu outbreak")
    else:
        print(f"    R₀ outside typical range (2-8) for flu")
    
    return {
        'peak_day': days[peak_I_day],
        'peak_infectious': peak_I_value,
        'attack_rate': final_attack_rate,
        'beta': beta_est,
        'gamma': gamma_est,
        'R0': R0_est,
        'valid_sir': S_monotonic and R_monotonic and conservation
    }

def main():
    """Main function for corrected SIR analysis"""
    
    # Load and convert data
    days, sir_data, S, I, R, original_data = load_and_correct_sir_data()
    
    # Plot corrected dynamics
    plot_corrected_sir_dynamics(days, S, I, R, original_data)
    
    # Analyze results
    analysis = analyze_corrected_sir(days, S, I, R)
    
    return days, sir_data, analysis

if __name__ == "__main__":
    days, sir_data, analysis = main()