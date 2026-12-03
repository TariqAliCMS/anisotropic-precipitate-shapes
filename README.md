# Anisotropic Precipitate Shapes

**2D KKS phase field with coherent elasticity on the GPU (CUDA)**

![language](https://img.shields.io/badge/language-CUDA%20C-76b900)
![GPU](https://img.shields.io/badge/GPU-cuFFT-blue)
![validated](https://img.shields.io/badge/checked-elastic%20anisotropy%20%26%20mass%20conservation-success)

GPU phase-field code for the growth of a coherent precipitate in a binary alloy. It combines
the **Kim–Kim–Suzuki (KKS)** phase-field model with **misfit elasticity** in a crystal with
cubic elastic anisotropy, all solved with FFTs on the GPU.

<p align="center">
  <img src="docs/figures/precipitate_growth.gif" width="100%"><br>
  <em>Composition field of a growing precipitate with 1 % misfit.
  Left: cubic anisotropy A = 3.3 gives a square. Middle: A = 0.3 gives the same square
  rotated by 45°. Right: no elasticity gives a circle.</em>
</p>

## Results at a glance

| Test | Expected | Result |
|---|---|---|
| Elastic anisotropy A = 3.3 (soft ⟨10⟩) | square, faces normal to x and y | A4 = **+0.099** |
| Elastic anisotropy A = 0.3 (soft ⟨11⟩) | same square rotated 45° | A4 = **−0.097** |
| No elasticity | circle | A4 = +0.001 |
| Grid artefact, (A4₃.₃ + A4₀.₃)/2 | 0 | **0.001** |
| Total solute | conserved | identical to 8 digits at every step |

A4 is the 4-fold shape factor of the interface R(θ): 0 for a circle, +0.139 for a perfect
square with faces normal to x and y, −0.139 for a perfect 45° diamond.

<p align="center"><img src="docs/figures/fig1_precipitate_shapes.png" width="100%"></p>

The precipitate outline every 2000 steps (colour = time). With elasticity, the shape is set
by the elastically soft directions of the crystal: ⟨10⟩ for A > 1, ⟨11⟩ for A < 1. Inverting
the anisotropy rotates the shape by 45° with the same strength, which shows the effect is
crystallographic and not an artefact of the square grid.

<p align="center"><img src="docs/figures/fig2_shape_and_growth.png" width="100%"></p>

- **(a)** The precipitate becomes more square as it grows, because elastic energy scales with
  the area while interface energy scales with the perimeter.
- **(b)** Misfit elasticity costs energy, so elastic precipitates grow more slowly than the
  elasticity-free one.

## Model

- **Phase field and composition:** KKS model. φ = 0 is the matrix and φ = 1 the precipitate.
  The composition is split into phase compositions c_α and c_β with equal chemical potential.
  Each phase has a parabolic free energy, f_α = f₀ (c − c_α,eq)² and f_β = f₀ (c − c_β,eq)².
  φ follows an Allen–Cahn equation, and c a Cahn–Hilliard-type diffusion equation.
- **Elasticity:** small-strain 2D micro-elasticity (in-plane strains) with an eigenstrain ε* h(φ) in the
  precipitate (ε*_xx = ε*, ε*_yy = `misfit_aniso`·ε*). Matrix and precipitate are cubic, given by
  shear modulus μ, Poisson ratio ν and Zener ratio A. The displacement field is found by an
  FFT-based iterative scheme, and the elastic driving force enters the φ equation.
- **Numerics:** semi-implicit Fourier-spectral time stepping with periodic boundaries,
  cuFFT on the GPU.

## Quick start

```bash
make                               # needs the CUDA toolkit (nvcc, cuFFT, cuBLAS); default -arch=sm_86
cd examples/square_A3.3
../../bin/aps2d                    # 512 x 512, 12 000 steps, ~3.5 min on an RTX 3060
```

Use `make ARCH=-arch=sm_XX` for another GPU. The program reads `control.txt`, which names the
parameter file (`input_params.txt`) and an echo file (`output_params.txt`).

Reproduce the figures after running all three examples:

```bash
pip install -r requirements.txt
python scripts/make_figures.py examples/square_A3.3 examples/diamond_A0.3 \
       examples/no_elasticity 512 docs/figures
python scripts/shape.py 512 examples/square_A3.3      # A4 and radius per snapshot
```

## Files

| File | Contents |
|---|---|
| `src/aps2d.cu` | main program: reads input, allocates GPU memory, runs the time loop |
| `src/read_input.cu` | reads `input_params.txt` |
| `src/initial_condition.cu` | single precipitate, random precipitates, or restart from `conf.*` |
| `src/time_loop.cu` | KKS phase-field and composition update in Fourier space |
| `src/elastic_initial_guess.cu` | displacement field of the homogeneous problem, used as a starting guess |
| `src/elastic_solver.cu` | inhomogeneous elasticity (FFT iteration), stresses, elastic driving force |
| `src/write_output.cu` | snapshots |
| `include/aps2d.h` | shared declarations |
| `scripts/shape.py` | precipitate radius and 4-fold shape factor A4 |
| `scripts/make_figures.py` | figures and animation |

## Input file `input_params.txt`

Read in this fixed order; the first word on each line is only a label.

| Key | Meaning |
|---|---|
| `nx ny`, `dx dy` | grid size and spacing |
| `Ln` | interface width |
| `interface_energy` | interfacial energy |
| `diffusivity`, `relax_coeff` | solute diffusivity, phase-field mobility |
| `dt`, `numsteps` | time step, number of steps |
| `T` | read, not used |
| `f0A f0B Vm alpha` | curvature of the phase free energies, molar volume, profile constant |
| `c_alpha_eq c_beta_eq`, `c0` | equilibrium compositions, matrix composition |
| `ppt_size vf` | precipitate radius; volume fraction for random precipitates |
| `mu_m nu_m Az_m`, `mu_p nu_p Az_p` | shear modulus, Poisson ratio, Zener ratio of matrix / precipitate |
| `epszero misfit_aniso` | misfit strain ε*; ε*_yy = `misfit_aniso`·ε* (1 = dilatational) |
| `applsigma` | applied stress, 6 Voigt components |
| `create_nuclei` | 0 single centred precipitate, 1 random by volume fraction, 2 random from nucleation theory |
| `t_prof1 t_prof2 numsteps_prof1 numsteps_prof2` | output every `t_prof1` steps up to `numsteps_prof1`, then every `t_prof2` |
| `time_elast`, `elast_int` | step at which elasticity starts; 1 = elasticity on |
| `interpolation` | read, not used |
| `initflag initcount` | 1 = new start; otherwise restart from `conf.<initcount>` |

## Output

| File | Contents |
|---|---|
| `conf.<step>` | binary: composition then φ, `nx·ny` doubles each, row-major (i, j). Also the restart file |
| `prof_gp.<step>` | text: `i j c φ` for plotting with gnuplot |
| `1Dprof.<step>` | text: `i c φ` along the horizontal centre line (j = ny/2) |

## Data

[`results/shape_vs_time.csv`](results/shape_vs_time.csv): radius, A4 and mean composition at every
snapshot of the three example runs.

## Author

Tariq Ali, Computational Materials Science Lab, School of Materials Science and Engineering,
Kookmin University, Seoul.
