import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def summarize_ebola_data():
    """Summarize key characteristics of the Ebola data"""
    print("Ebola Data Summary for SIR Inference")
    print("=" * 50)
    
    # Load the Ebola CSV data
    data_path = os.path.join(os.path.dirname(__file__), 'pytorch_sbm_sde_vi', 'data', 'sir', 'ebola.csv')
    data = pd.read_csv(data_path)
    
    # Extract the three regions
    regions = ['guinea', 'liberia', 'sierraleone']
    
    # Population estimates
    population_estimates = {
        'guinea': 12000000,      # ~12M
        'liberia': 4500000,      # ~4.5M  
        'sierraleone': 7000000   # ~7M
    }
    
    print(f"Dataset: {data.shape[0]} days, {data.shape[1]-1} regions")
    print(f"Time period: Days {data['time'].min()} to {data['time'].max()}")
    print()
    
    # Create summary table
    print("REGION SUMMARY:")
    print("-" * 80)
    print(f"{'Region':<12} {'Total Cases':<12} {'Peak Day':<10} {'Peak Cases':<12} {'Attack Rate':<12}")
    print("-" * 80)
    
    for region in regions:
        daily_cases = data[region].values
        cumulative_cases = np.cumsum(daily_cases)
        peak_day = np.argmax(daily_cases) + 1
        peak_cases = daily_cases.max()
        attack_rate = (cumulative_cases[-1] / population_estimates[region]) * 100
        
        print(f"{region.title():<12} {cumulative_cases[-1]:<12} {peak_day:<10} {peak_cases:<12} {attack_rate:.3f}%")
    
    print()
    print("KEY INSIGHTS FOR SIR MODELING:")
    print("-" * 40)
    print("1. Very low attack rates (< 0.2% of population)")
    print("2. Clear epidemic curves with distinct peaks")
    print("3. Different timing and magnitude across regions")
    print("4. Data represents daily new cases (not cumulative)")
    print("5. Need to convert to SIR format for inference")
    print()
    
    # Show sample of the data
    print("SAMPLE DATA (first 10 days):")
    print("-" * 40)
    print(data.head(10).to_string(index=False))
    print()
    
    # Show data characteristics
    print("DATA CHARACTERISTICS:")
    print("-" * 40)
    for region in regions:
        daily_cases = data[region].values
        print(f"{region.title()}:")
        print(f"  - Non-zero days: {np.sum(daily_cases > 0)} out of {len(daily_cases)}")
        print(f"  - Mean daily cases: {np.mean(daily_cases):.1f}")
        print(f"  - Std daily cases: {np.std(daily_cases):.1f}")
        print(f"  - Max daily cases: {np.max(daily_cases)}")
        print()

if __name__ == "__main__":
    summarize_ebola_data() 