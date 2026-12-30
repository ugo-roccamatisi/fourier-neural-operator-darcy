# Fourier Neural Operator on Darcy flow

Operator learning lab: learning the map from a permeability field $a(x,y)$ to the pressure field $u(x,y)$ solving the Darcy equation $-\nabla \cdot (a \nabla u) = f$, and comparing a (Tensorized) Fourier Neural Operator with a U-Net baseline, including on grids finer than the training grid. Based on the *Training on Darcy Flow* notebook of the [NeuralOperator](https://github.com/neuraloperator/neuraloperator) bootcamp.

![One test case on the 32x32 grid](docs/example.png)

*One test case on the 32×32 grid, networks trained on 16×16 only. The colour scale is shared and saturates in yellow.*

This started as a deep learning lab ([notebook](fno_darcy_flow.ipynb)). I then reran the comparison with five runs per setting, better tuned U-Nets and a simple reference: predict on the coarse grid, then interpolate. The results changed the conclusion of the lab. They are written up in a [5-page article](report/article_fno_darcy.pdf) (in French).

## Results

Relative errors in %, 1,000 training samples, 50 epochs, mean over 5 runs and 50 test cases:

| Model | Parameters | Pressure, 16×16 | Pressure, 32×32 direct | Pressure, 32×32 interpolated | Flux, 32×32 direct | Flux, 32×32 interpolated |
|---|---:|---:|---:|---:|---:|---:|
| TFNO | 23 k | 7.9 | 10.9 | **8.2** | **29.4** | 33.8 |
| U-Net | 3.1 M | 8.6 | 114.9 | 8.9 | 144.1 | 33.9 |
| Small U-Net | 12 k | 9.9 | 103.6 | 10.1 | 143.6 | 36.5 |

- **On the training grid, the gap is small.** A 12 k parameter U-Net comes close to the TFNO. Tuning matters more than the architecture.
- **On a finer grid, the U-Nets fail when used directly**, while the TFNO still works. But coarse prediction plus interpolation fixes the U-Nets and beats the direct TFNO on the pressure.
- **The direct TFNO keeps an advantage on the flux** $\mathbf{v} = -a\nabla u$, because it sees the exact position of the material boundaries. This needs enough data: with 256 samples the two approaches are equivalent.
- **Too many Fourier modes hurt the change of grid**: with 16 modes instead of 12, the flux error rises from 29.4% to 48.4%, although nothing shows on the training grid.

![Errors of each run](docs/errors.png)

![Effect of the number of modes and error spectrum](docs/modes.png)

**Limits:** 50 test cases, small grids, a single refinement factor. Gaps below one point between the TFNO and the large U-Net should not be over-interpreted.

The notebook also contains the original ablations (loss, width, depth, full FNO) and a Navier-Stokes bonus: a one-step FNO rolled out over 20 time steps.

## Repository layout

```text
.
├── fno_darcy_flow.ipynb              # the original lab, executed
├── fno_unet_interpolation_study.py   # the study of the article
├── report/article_fno_darcy.pdf      # Article (French)
├── docs/                             # Figures used in this README
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook fno_darcy_flow.ipynb

python fno_unet_interpolation_study.py --budget small           # 256 samples, about 2 min on CPU
python fno_unet_interpolation_study.py --budget large           # 1,000 samples, about 45 min on CPU
python fno_unet_interpolation_study.py --budget large --modes   # number of Fourier modes
```

The Darcy dataset is downloaded automatically by `neuraloperator`. The notebook runs on CPU; on a GPU, simply increase `n_train` and `n_epochs`. The 64×64 test set could not be downloaded in the environment used for the saved run, so the notebook fell back to the 16×16 and 32×32 test sets; on Colab, all three load normally.

## Context

Lab of the deep learning course at Centrale Lille. The lab statement and starter code were provided by the teaching staff; the implementation choices, experiments and analysis are my own. More on my [portfolio](https://ugo-roccamatisi.github.io).
