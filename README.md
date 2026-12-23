# PINN for a damped oscillator

A small physics-informed neural network (PINN) that solves the damped spring-mass equation without seeing any solution data. It is trained only on the differential equation and the initial conditions, then checked against the exact solution.

I built this to learn how PINNs work and which training choices matter.

![Model 8 against the exact solution](results/model8.png)

## Problem

$$m\,x'' + c\,x' + k\,x = 0, \qquad x(0) = 1, \quad x'(0) = 0$$

with m = 1, c = 4, k = 100, for t from 0 to 5.

## Method

- **Network:** t → x(t), with 3 hidden layers of 32 tanh units
- **Derivatives:** x' and x'' from PyTorch autograd
- **Loss:** λ_phys × mean squared ODE residual + λ_ic × squared initial-condition error, with λ_ic = 1
- **Training:** Adam (learning rate 1e-3), followed by L-BFGS in float64 for the final model

## Results

Maximum absolute error against the exact solution, for seeds 0, 1, 2 and 3:

| Model | Change tested | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|---|---|
| 1 | Baseline, λ_phys = 1e-4 | 0.1020 | 0.1072 | 0.1194 | 0.1320 | 0.1151 |
| 2 | Input rescaled to [-1, 1] | 0.0863 | 0.1736 | 0.1047 | 0.0915 | 0.1140 |
| 3 | Learning-rate schedule | 0.1514 | 0.0590 | 0.1786 | 0.1655 | 0.1386 |
| 4 | λ_phys = 1e-3 | 0.0414 | 0.0503 | 0.0505 | 0.0494 | 0.0479 |
| 5 | λ_phys = 1e-2 | 0.0461 | 0.0760 | 0.0436 | 0.0295 | 0.0488 |
| 6 | λ_phys = 1e-2, 20,000 steps | 0.0171 | 0.0434 | 0.0393 | 0.0269 | 0.0317 |
| 7 | λ_phys = 1e-3, 20,000 steps | 0.0396 | 0.0493 | 0.0544 | 0.0388 | 0.0455 |
| **8** | **Model 6, then L-BFGS** | **0.0076** | **0.0094** | **0.0042** | **0.0037** | **0.0062** |

Relative L2 error of model 8: 1.35%

## What I found

- **L-BFGS after Adam helped most.** It cut the mean error about five times and brought every seed under 0.01.
- **A larger physics weight helped.** Raising λ_phys from 1e-4 to 1e-3 more than halved the mean error.
- **Longer training helped only at λ_phys = 1e-2.** At 1e-3 it made little difference.
- **Input rescaling made no difference on average**, and the learning-rate schedule gave inconsistent results.
- **Single runs were misleading.** The error of model 3 ranged from 0.059 to 0.179 depending only on the seed.

## Limitations

- The settings were chosen by comparing with the exact solution, which a real problem would not provide.
- The smallest late oscillations (around t = 2.2) are still not captured well.
- The network is trained for one set of m, c and k, and is not valid beyond t = 5.
- Four seeds is a small sample, so small differences between models should not be over-read.

## Running it

```
pip install -r requirements.txt
```

Then open `pinn_damped_oscillator.ipynb` and run all cells. It was developed on Kaggle.

## Next

A PINN like this needs to be trained for every new problem (every change in the initial conditions or the differential equations). I want to explore a method to predict the weights of a PINN just by looking at the physical constants.
