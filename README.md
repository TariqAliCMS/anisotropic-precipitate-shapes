# Anisotropic Precipitate Shapes

**2D KKS phase field with coherent elasticity on the GPU (CUDA)**

![language](https://img.shields.io/badge/language-CUDA%20C-76b900)
![GPU](https://img.shields.io/badge/GPU-cuFFT-blue)
![validated](https://img.shields.io/badge/checked-elastic%20anisotropy%20%26%20mass%20conservation-success)

GPU phase-field code for the growth of a coherent precipitate in a binary alloy. It combines
the **Kim–Kim–Suzuki (KKS)** phase-field model with **misfit elasticity** in a crystal with
cubic elastic anisotropy, all solved with FFTs on the GPU.

<p align="center">
  <img src="https://raw.githubusercontent.com/TariqAliCMS/anisotropic-precipitate-shapes/3ce39c23643aa131bfe5962fac3dfce1412573d5/docs/figures/precipitate_growth.gif" width="100%"><br>
  <em>Top: phase field φ (white: matrix, red: precipitate; black band: diffuse interface, 0 < φ < 1). Bottom: composition c,
  coloured relative to each run's initial matrix composition c∞, showing the diffusion field (cream: c∞, blue: solute-depleted matrix, red: precipitate).
  Precipitates with 1 % misfit, each grown from a small round seed.
  From left: cubic anisotropy A = 3.3 gives a square; A = 0.3 the same square rotated by 45°;
  no elasticity a circle; at high supersaturation (c∞ = 45 %) A = 4 grows a four-armed star,
  while isotropic elasticity (A = 1) stays nearly round.</em>
</p>

## Results at a glance

| Test | Expected | Result |
|---|---|---|
| Elastic anisotropy A = 3.3 (soft ⟨10⟩) | square, faces normal to x and y | A4 = **+0.105** |
| Elastic anisotropy A = 0.3 (soft ⟨11⟩) | same square rotated 45° | A4 = **−0.102** |
| No elasticity | circle | A4 = +0.001 |
| Grid artefact, (A4₃.₃ + A4₀.₃)/2 | 0 | **0.002** |
| Total solute | conserved | identical to 8 digits at every step |

A4 is the 4-fold shape factor of the interface R(θ): 0 for a circle, +0.139 for a perfect
square with faces normal to x and y, −0.139 for a perfect 45° diamond.

<p align="center"><img src="docs/figures/fig1_precipitate_shapes.png" width="100%"></p>

The precipitate outline from the seed (dark) to the end of the run (yellow) for all five cases. With elasticity, the shape is set
by the elastically soft directions of the crystal: ⟨10⟩ for A > 1, ⟨11⟩ for A < 1. Inverting
the anisotropy rotates the shape by 45° with the same strength, which shows the effect is
crystallographic and not an artefact of the square grid.

<p align="center"><img src="docs/figures/fig2_shape_and_growth.png" width="100%"></p>

- **(a)** The precipitate becomes more square as it grows, because elastic energy scales with
  the area while interface energy scales with the perimeter.
- **(b)** Misfit elasticity costs energy, so elastic precipitates grow more slowly than the
  elasticity-free one.

## Star-shaped growth at high supersaturation

With a small seed (radius 1 in a 204.8 × 204.8 box, grid 0.2), interface width 1.6,
γ = 0.12, G = 550, ν = 0.3 and misfit ε* = 1 %, the precipitate first grows as a square and
then turns into a **four-armed star**: the faces become concave and the corners run ahead
along the diagonals ⟨11⟩. The shape is measured by the ratio of the radius along the
diagonals to the radius along x and y (arm/face): 1 for a circle, √2 for a square.

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/anisotropic-precipitate-shapes/3ce39c23643aa131bfe5962fac3dfce1412573d5/docs/figures/fig3_star_vs_anisotropy.png" width="100%"><br>
<em>Phase field φ (top) and composition c (bottom) at the same mean radius.</em></p>

| c∞ = 45 %, same mean radius (142 cells) | A = 4 | A = 3 | A = 2 | A = 1 |
|---|---|---|---|---|
| arm/face | **2.30** | **2.28** | **2.08** | 0.86 |

- **The star is caused by the elastic anisotropy.** Without it (A = 1) the same
  supersaturation gives no arms. Stronger anisotropy gives sharper arms, saturating above A = 3.
- The A = 1 particle shows four weak bumps along x and y, the opposite directions to the
  star arms. This is the square grid, amplified by fast growth; it is far weaker than the
  star and points the other way.

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/anisotropic-precipitate-shapes/3ce39c23643aa131bfe5962fac3dfce1412573d5/docs/figures/fig4_star_vs_supersaturation.png" width="100%"><br>
<em>Phase field φ (top) and composition c (bottom) at the same mean radius.</em></p>

| A = 4, same mean radius (112 cells) | c∞ = 45 % | c∞ = 35 % | c∞ = 25 % |
|---|---|---|---|
| arm/face | **1.99** | **1.76** | **1.51** |

- **Higher supersaturation makes a sharper star.** At 25 % the precipitate is still a
  square with slightly concave faces; at 45 % it has long arms.

<p align="center"><img src="docs/figures/fig5_star_growth.png" width="100%"></p>

- **(a)** The stars grow about 10 % faster than the round A = 1 particle: their arms reach out
  into matrix that is not yet depleted of solute.
- **(b)** Above a mean radius of about 60 cells (12 length units) arm/face passes √2 (dotted
  line): the faces turn concave and the square becomes a star. The arms keep lengthening as it
  grows. Total solute is conserved to 10⁻¹⁵ in every run.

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
../../bin/aps2d                    # 512 x 512, 36 000 steps, ~10 min on an RTX 3060
```

Use `make ARCH=-arch=sm_XX` for another GPU. The program reads `control.txt`, which names the
parameter file (`input_params.txt`) and an echo file (`output_params.txt`).

Reproduce the figures after running all three examples:

```bash
pip install -r requirements.txt
python scripts/make_figures.py examples/square_A3.3 examples/diamond_A0.3 \
       examples/no_elasticity 512 docs/figures examples/star_A4_c0.45 examples/star_A1_c0.45 1024
python scripts/shape.py 512 examples/square_A3.3      # A4 and radius per snapshot
```

Star-growth runs (1024 × 1024, about 6 min each for 5000 steps on an RTX 3060):

```bash
for d in examples/star_*; do (cd $d && ../../bin/aps2d); done
mkdir -p star_runs && for d in examples/star_*; do ln -s ../$d star_runs/${d#examples/star_}; done
python scripts/star_figures.py star_runs 1024 docs/figures results
```

The animation at the top combines the three examples with two star runs:

```bash
python scripts/header_movie.py examples/square_A3.3 512 128 "square, A = 3.3" \
       examples/diamond_A0.3 512 128 "diamond, A = 0.3" examples/no_elasticity 512 128 "no elasticity" \
       examples/star_A4_c0.45 1024 260 "star, A = 4" examples/star_A1_c0.45 1024 260 "isotropic, A = 1" \
       docs/figures/precipitate_growth.gif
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
| `scripts/make_figures.py` | shape and growth figures |
| `scripts/header_movie.py` | the five-panel animation at the top |
| `scripts/star_figures.py` | star-growth figures, animation and shape table |
| `examples/star_*` | inputs for the six star-growth runs (A = 4, 3, 2, 1 at c∞ = 45 %; c∞ = 35 % and 25 % at A = 4) |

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
[`results/star_shapes.csv`](results/star_shapes.csv): radius, A4 and arm/face ratio at every
snapshot of the six star-growth runs.

## Author

Tariq Ali, Computational Materials Science Lab, School of Materials Science and Engineering,
Kookmin University, Seoul.
