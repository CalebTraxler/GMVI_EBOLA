# Ebola GMVI Fixed - Gaussian Markov Variational Inference for Ebola Data

This repository contains the working implementation of Gaussian Markov Variational Inference (GMVI) for Ebola outbreak data using the SIR epidemiological model.

## Files

- `ebola_gmvi_fixed.py` - Main script that implements GMVI for Ebola data
- `pytorch_sbm_sde_vi/` - Required framework dependencies including SIR model and GMVI implementation
- `requirements.txt` - Python package dependencies

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Ebola GMVI analysis:
```bash
python ebola_gmvi_fixed.py
```

## What it does

The script performs variational inference on Ebola outbreak data from three West African countries (Guinea, Liberia, Sierra Leone) using:

- **SIR Model**: Susceptible-Infected-Recovered epidemiological model
- **GMVI**: Full-rank Gaussian Markov Variational Inference
- **Data**: Real Ebola case data from the 2014-2016 outbreak

## Key Features

- Fixed observation model using professor's approach: `cumulative_cases ≈ (N-S)`
- Proper scaling for realistic population sizes
- Full-rank variational inference for better posterior approximation
- Regional comparison across Guinea, Liberia, and Sierra Leone
- Automatic plotting and result saving

## Output

The script generates:
- Posterior parameter estimates (β, γ, R₀)
- Trajectory plots for S(t) and I(t)
- Comparison plots across regions
- Saved results in `.pt` format

## Dependencies

- PyTorch >= 1.9.0
- Pandas >= 1.3.0
- NumPy >= 1.21.0
- Matplotlib >= 3.4.0
