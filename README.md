# PINN Robustness under Synthetic Gaussian Noise

This repository contains the code and output files for the controlled synthetic noise-robustness experiment used in the revised manuscript:

**A Physics-Informed Neural Network Solver for a Simplified Scalar Angular Teukolsky-Like Equation**

## Purpose

The experiment evaluates the numerical stability of a reduced Physics-Informed Neural Network (PINN) formulation under controlled synthetic Gaussian noise.

The goal is not to validate the method under real observational noise, but to provide an initial robustness check under synthetic noise-contaminated conditions.

## Files

- `PINN Robustness under Synthetic Gaussian Noise.py`  
  Python script used to train the clean reference PINN and the noisy PINN models.

- `noise_robustness_results.csv`  
  CSV file containing the final loss values and relative reconstruction errors for each tested Gaussian noise level.

- `pinn_noise_robustness.png.png`  
  Figure showing the relative reconstruction error as a function of the Gaussian noise level.

## Noise levels

The tested Gaussian noise levels are:

```text
sigma = 0.00, 0.01, 0.03, 0.05, 0.10
