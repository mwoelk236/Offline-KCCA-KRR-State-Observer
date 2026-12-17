# Offline KCCA–KRR State Observer

Python code for data-driven nonlinear state observation of controlled systems with kernel canonical correlation analysis (KCCA), applied to the case studies of

> M. Woelk and W. Tang, *Data-driven nonlinear state observation for controlled systems: A kernel method and its analysis*, The Canadian Journal of Chemical Engineering, 103(3), 1122–1138, 2025.

The observed states are the canonical variates of past input–output data that are maximally correlated with future input–output data. This repository revisits the three case studies of the paper with the offline (batch) KCCA–KRR pipeline developed for the online extension of this work, [Online-KCCA-KRR-State-Observer](https://github.com/mwoelk236/Online-KCCA-KRR-State-Observer). The observed states $\xi_k$ and the current input $u_k$ are mapped to the succeeding output $y_{k+1}$ by kernel ridge regression (KRR). This one-step-ahead output prediction uses only measured quantities and is the main measure of observer performance. The output predictor and the hyperparameter selection differ from the original study, so the numerical results differ from those reported in the paper.

---

## Method

### Past and future vectors

For a horizon length $d$, the past and future input–output vectors at time $k$ are

$$
z_-(k) = \mathrm{col}\left(u_{k-d},\dots,u_{k-1},\ y_{k-d+1},\dots,y_k\right), \qquad
z_+(k) = \mathrm{col}\left(u_k,\dots,u_{k+d-1},\ y_{k+1},\dots,y_{k+d}\right).
$$

Both vectors carry the information of the state $x_k$ for an observable system, and KCCA extracts this shared information.

### KCCA with LS-SVM regularization

With the centered Gram matrices $K_\pm \in \mathbb{R}^{N\times N}$ of a Gaussian kernel $\kappa(z,z') = \exp\left(-\lVert z-z'\rVert^2 / 2\sigma^2\right)$, the coefficient matrices $W_\pm \in \mathbb{R}^{N\times M}$ solve the generalized eigenvalue problem

```math
\begin{bmatrix} 0 & K_+ \\ K_- & 0 \end{bmatrix}
\begin{bmatrix} W_- \\ W_+ \end{bmatrix}
=
\begin{bmatrix} \nu K_- + I_N & 0 \\ 0 & \nu K_+ + I_N \end{bmatrix}
\begin{bmatrix} W_- \\ W_+ \end{bmatrix} \Gamma^{-1},
```

for the $M$ largest generalized eigenvalues, with the normalization $\tfrac{1}{N} W_\pm^\top K_\pm^2 W_\pm = I_M$. Eliminating $W_+$ gives an equivalent symmetric eigenvalue problem,

$$
K_-^{1/2}(\nu K_- + I_N)^{-1/2}\ K_+(\nu K_+ + I_N)^{-1}\ (\nu K_- + I_N)^{-1/2}K_-^{1/2}\ v = \gamma^2 v ,
$$

which is solved in `kcca_observer/kcca.py`. It returns real eigenvectors in descending order and is checked against the block formulation in `tests/test_kcca.py`. The observed state for a new past vector is

$$
\xi_k = W_-^\top \bar{k}_-\left(z_-(k)\right),
$$

where $\bar{k}_-$ is the vector of kernel evaluations with the training samples, centered with the training statistics.

### Output prediction

The succeeding output is predicted from $s_k = \mathrm{col}(\xi_k, u_k)$ by KRR with a Laplacian kernel $\kappa_s(s,s') = \exp\left(-\zeta \lVert s-s'\rVert_1\right)$,

$$
\hat{y}_{k+1} = C^\top k_s(s_k), \qquad C = (K_s + \alpha I_N)^{-1} Y .
$$

The predictor needs only the past inputs and outputs (through $\xi_k$) and the current input, so its error can be evaluated on measured data alone. By Theorem 4 of the paper, a small prediction error indicates that $\xi_k$ carries the state information.

### Hyperparameter selection

Each record is split chronologically into training, validation and test segments (70/15/15). Past and future vectors are built within each segment, so no validation or test sample enters the training Gram matrices. Inputs, outputs and states are standardized with the training statistics. KCCA and KRR are fitted on the training segment, and $(\sigma, \nu, \zeta, \alpha)$ are selected jointly by a grid search that minimizes the validation RMSE of $\hat{y}_{k+1}$. The eigendecompositions of the Gram matrices are computed once per $\sigma$ and reused for all $\nu$.

### State correspondence (simulation diagnostic)

The true states are not used by the observer and are not available in practice. In simulation they can serve as an additional check, and a separate KRR model regresses $x_k$ on $\xi_k$ (Remark 2 of the paper), with its own $(\zeta, \alpha)$ selected on the validation segment.

---

## Repository structure

```
Offline-KCCA-KRR-State-Observer/
├── kcca_observer/
│   ├── data.py          # past/future vectors, chronological split, scaling
│   ├── kernels.py       # Gaussian and Laplacian kernels, centering
│   ├── kcca.py          # LS-SVM KCCA solver and observer
│   ├── krr.py           # kernel ridge regression
│   ├── tuning.py        # grid search on the validation segment
│   ├── pipeline.py      # split, tune, fit and evaluate one record
│   ├── simulate.py      # zero-order-hold simulation (RK45)
│   ├── systems.py       # case-study systems
│   ├── ekf.py           # continuous-time EKF benchmark
│   └── plotting.py      # figures and summary.json
├── examples/
│   ├── case1_verdult.py
│   ├── case2_sastry.py  # nominal, disturbed and EKF comparison
│   └── case3_cstr.py
├── results/             # figures, summary.json and grid_search.csv per case
├── tests/
└── requirements.txt
```

## Installation and usage

```bash
git clone https://github.com/mwoelk236/Offline-KCCA-KRR-State-Observer.git
cd Offline-KCCA-KRR-State-Observer
pip install -r requirements.txt

python examples/case1_verdult.py
python examples/case2_sastry.py            # both variants, or pass nominal / disturbed
python examples/case3_cstr.py

python tests/test_data.py && python tests/test_kcca.py
```

Each script simulates the system with a fixed random seed, runs the grid search and writes its figures, `summary.json` (settings, selected hyperparameters, RMSE values) and `grid_search.csv` to `results/<case>/`. On a two-core machine, case 1 takes about 30 s, and each variant of case 2 and case 3 takes about 3 min.

---

## Case studies

| | Case 1 | Case 2 | Case 3 |
|---|---|---|---|
| System | Verdult et al., Eq. (42) | Sastry, Eq. (44) and (45) | Exothermic CSTR, Eq. (50) |
| Output | $y = x_1$ | $y = x_1$ | $y = x_2$ |
| Input | $u \sim \mathcal{U}[-0.5, 0.5]$ | $u \sim \mathcal{U}[1.0, 1.1]$ | $u = 1.048 + \delta,\ \delta \sim \mathcal{U}[-0.2, 0.2]$ |
| Sampling time | 0.05 | 0.05 | 0.05 |
| Samples | 600 | 2400 | 2400 |
| Initial state | $x(0) = 0$ | $x(0) = 0$, first 150 samples discarded | $x(0) = x^\ast$, first 150 samples discarded |
| Horizon $d$ | 2 | 40 | 40 |
| Observed states $M$ | 2 | 8 | 8 |

Notes on the settings

- **Case 2.** The record has 2400 samples. With a chronological split and $d = 40$, a record of 1200 samples leaves 5 s of usable validation and test data each. Such short segments can contain excursions outside the training data, and the selected model then depends on the random seed.
- **Case 2 with disturbances.** The disturbances of Eq. (45) are $d_1, d_2 \sim \mathcal{N}(0, 0.01^2)$, held constant over each sampling interval and not available to the observer.
- **Case 2, EKF benchmark.** The continuous-time EKF of Eq. (46)–(48) uses $Q = I_2$, $R = 1$, $P(0) = I_2$ and $\hat{x}(0) \sim \mathcal{N}(0, I_2)$, with the output $y = x_1$, i.e. $C = [1\ \ 0]$. It runs over the same record, and its RMSE is evaluated on the same test samples as the KCCA–KRR observer.
- **Case 3.** States and input are in deviation coordinates about the middle equilibrium $x^\ast = (0.5088, 1.0777)$ at $u = 1.048$, which is a saddle point. Each input level is held for 20 samples (one time unit). The reactor then moves between the two stable equilibria through the neighbourhood of $x^\ast$ several times, so the data cover the region around $x^\ast$.

## Results

Test-segment results of the current scripts. NRMSE is the RMSE divided by the standard deviation of the signal over the record.

### Output prediction

One-step-ahead prediction $\hat{y}_{k+1} = p(\xi_k, u_k)$ on the test segment, with the hyperparameters selected on the validation segment.

| Case | $(\sigma, \nu, \zeta, \alpha)$ | RMSE $y_{k+1}$ | NRMSE $y_{k+1}$ |
|---|---|---|---|
| 1 | $(31.6,\ 10^{4},\ 10^{-2},\ 10^{-6})$ | $9.2 \times 10^{-3}$ | 0.013 |
| 2, nominal | $(316,\ 10^{5},\ 10^{-4},\ 10^{-8})$ | $7.7 \times 10^{-6}$ | 0.002 |
| 2, disturbed | $(316,\ 10^{5},\ 10^{-3},\ 10^{-2})$ | $6.7 \times 10^{-4}$ | 0.17 |
| 3 | $(31.6,\ 10^{5},\ 10^{-4},\ 10^{-8})$ | $3.9 \times 10^{-4}$ | 0.009 |

| Case 1 | Case 3 |
|---|---|
| ![](results/case1_verdult/output_prediction.png) | ![](results/case3_cstr/output_prediction.png) |
| Output prediction, case 1. | Output prediction, case 3. |

With the input range of case 2 the system stays close to its equilibrium and behaves almost linearly, and the selected hyperparameters lie toward the near-linear limit of the kernels (large $\sigma$ and $\nu$, small $\zeta$). In the disturbed case, $\xi_k$ uses data up to time $k$ only, so the disturbance over one sampling interval cannot be predicted, which bounds the attainable accuracy.

### State correspondence

NRMSE of the regression of $x_k$ on $\xi_k$ on the test segment. For case 2 the EKF estimate is listed for comparison.

| Case | NRMSE $(x_1, x_2)$ |
|---|---|
| 1 | (0.007, 0.058) |
| 2, nominal | (0.002, 0.007) |
| 2, nominal, EKF | (0.016, 0.017) |
| 2, disturbed | (0.088, 0.35) |
| 3 | (0.041, 0.013) |

---

## Implementation notes

- The Gaussian kernel is written with $2\sigma^2$ in the denominator, as in the online extension. Eq. (41) of the paper uses $\sigma^2$, so values of $\sigma$ differ by a factor of $\sqrt{2}$ between the two conventions.
- A large $\nu$ corresponds to weak regularization in this formulation.
- The canonical directions are normalized with the factor $1/N$, so the observed states of the training data have unit mean square. The sign of each direction is fixed so that its largest training value is positive.

## Citation

If you use this code, please cite

```bibtex
@article{woelk2025data,
  title     = {Data-driven nonlinear state observation for controlled systems: {A} kernel method and its analysis},
  author    = {Woelk, Moritz and Tang, Wentao},
  journal   = {The Canadian Journal of Chemical Engineering},
  volume    = {103},
  number    = {3},
  pages     = {1122--1138},
  year      = {2025},
  publisher = {Wiley Online Library}
}
```

## Acknowledgments

This research was supported by the faculty start-up fund from the Department of Chemical and Biomolecular Engineering at NC State University.

## Contact

Moritz Woelk, Department of Chemical and Biomolecular Engineering, North Carolina State University.
For questions about the code, please open an issue in this repository.
