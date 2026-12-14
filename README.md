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

## Code

The source code is not publicly available. This repository contains the results, figures and data only. Access to the code can be requested from the author.

## Data

[`results/shape_vs_time.csv`](results/shape_vs_time.csv): radius, A4 and mean composition at every
snapshot of the three example runs.
[`results/star_shapes.csv`](results/star_shapes.csv): radius, A4 and arm/face ratio at every
snapshot of the six star-growth runs.

## Author

Tariq Ali, School of Materials Science and Engineering,
Kookmin University, Seoul.
