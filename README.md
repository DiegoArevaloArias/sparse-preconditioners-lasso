# Sparse Preconditioners via LASSO

Building sparse approximate inverse preconditioners for GMRES from a convex LASSO formulation, solved with coordinate descent.

Presented at the **30th International Conference on Domain Decomposition Methods (DD30)**, in the minisymposium *Numerical Analysis Across a Land of Diversity*, Bogotá, 2026.
Author: Diego Alejandro Arévalo Arias, Department of Mathematics, Universidad Nacional de Colombia.

📄 [Slides (PDF)](Slides.pdf)

## 1. Motivation

We want to solve large, sparse linear systems $`Ax = b`$ with GMRES. GMRES degrades on ill-conditioned matrices or matrices with correlated columns, so we use **right preconditioning**:

```math
AMy = b, \qquad x = My, \qquad \text{with } AM \approx I .
```

Since $`A^{-1}`$ is usually dense, we need a **sparse** approximation $`M`$.

## 2. GMRES in brief

Starting from $`r_0 = b - Ax_0`$, GMRES looks for the best approximation in the Krylov subspace

```math
\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0,\ Ar_0,\ \dots,\ A^{m-1}r_0\},
```

with $`x_m = x_0 + z`$, $`z \in \mathcal{K}_m(A, r_0)`$, minimizing $`\Vert b - Ax_m \Vert_2`$. The Arnoldi process builds an orthonormal basis $`V_m`$ with $`AV_m = V_{m+1}\bar{H}_m`$, where $`\bar{H}_m`$ is upper Hessenberg. The problem then reduces to a small least-squares problem:

```math
y_m = \arg\min_{y} \Vert \beta e_1 - \bar{H}_m y \Vert_2, \qquad x_m = x_0 + V_m y_m .
```

Storage grows as $`O(nm)`$ and orthogonalization as $`O(nm^2)`$, which motivates restarting (GMRES($`m`$)) and good preconditioners.

## 3. Primal problem

The ideal sparse approximate inverse problem is

```math
\min_{M} \ \Vert AM - I \Vert_F^2 \quad \text{s.t.} \quad \operatorname{nnz}(M) \le K ,
```

which is combinatorial and non-convex. Replacing the nonzero count with the entrywise $`\ell_1`$ norm, $`\Vert M \Vert_1 = \sum_{i,j} \lvert M_{ij} \rvert`$, gives the convex **LASSO formulation**

```math
\min_{M} \ \Vert AM - I \Vert_F^2 + \alpha \Vert M \Vert_1 ,
```

where $`\alpha`$ controls the trade-off between accuracy and sparsity. Because

```math
\Vert AM - I \Vert_F^2 = \sum_{i=1}^{n} \Vert A m_i - e_i \Vert_2^2 ,
```

the problem splits into $`n`$ independent column problems, which can be solved in parallel:

```math
\min_{m_i} \ \Vert A m_i - e_i \Vert_2^2 + \alpha \Vert m_i \Vert_1 .
```

## 4. Dual problem

Introducing $`z_i = A m_i`$ and using the conjugates $`f^*(\nu) = \nu^\top e_i + \tfrac{1}{4}\Vert \nu \Vert_2^2`$ and $`g^*(s) = 0`$ if $`\Vert s \Vert_\infty \le \alpha`$ (and $`+\infty`$ otherwise), the dual is

```math
\max_{\lambda_i} \ \lambda_i^\top e_i - \frac{1}{4}\Vert \lambda_i \Vert_2^2
\quad \text{s.t.} \quad \Vert A^\top \lambda_i \Vert_\infty \le \alpha .
```

Here $`\lambda_i`$ is a scaled residual. Only the coordinates whose correlation with the residual reaches the threshold $`\alpha`$ stay active, which explains the sparsity. Strong duality holds because the primal is convex and the constraint is affine.

## 5. Coordinate descent

Fixing every coordinate except $`j`$ gives the partial residual $`r_j = e_i - \sum_{k \ne j} A_k m_k`$ and the scalar subproblem

```math
\min_{z} \ \Vert A_j z - r_j \Vert_2^2 + \alpha \lvert z \rvert ,
```

whose closed-form solution is the **soft-thresholding operator**

```math
z = \frac{S\!\left(A_j^\top r_j,\ \alpha/2\right)}{A_j^\top A_j},
\qquad S(u, \lambda) = \operatorname{sign}(u)\,\max\left(\lvert u \rvert - \lambda,\ 0\right).
```

If the correlation $`A_j^\top r_j`$ is small, the coordinate is set to zero. Each update only costs inner products.

## 6. Experiments

- **9 matrix families:** Random Sparse, Low Rank Blocks, Overlapping Groups, SBM, 2D Laplacian (PDE), Tridiagonal Decay and Known Sparse Inverse, plus two hard cases, 2D Convection-Diffusion and Ill-Scaled.
- **Baselines:** no preconditioner, Jacobi, ILU and SPAI.
- **Sizes:** $`n = 1000`$ (4 seeds) and $`n = 3000`$. The parameters $`\alpha`$ and $`k`$ are chosen by internal cross-validation.
- **Controlled comparison:** SPAI and LASSO use the same candidate pattern and the same least-squares refinement, so any difference comes only from the $`\ell_1`$ pruning.

## 7. Results

**Nonzeros saved by LASSO compared with SPAI**

| Matrix | Avg. candidate pattern size | Savings, n = 1000 | Savings, n = 3000 |
|---|---|---|---|
| Low Rank Blocks | 12.97 | 23.0% | 42.6% |
| Random Sparse | 20.94 | 4.0% | — |
| Overlapping Groups | 21.56 | 0.5% | 2.0% |
| SBM | — | 1.1% | 1.2% |
| PDE 2D Laplacian | 4.88 | 0.0% | 0.0% |
| Tridiag Decay | 3.00 | 0.0% | 0.0% |

**Time ratios, LASSO / SPAI** (values below 1 favor LASSO)

| Matrix | Solve | Setup |
|---|---|---|
| Random Sparse | 1.24 | 2.18 |
| Low Rank Blocks | 1.20 | 1.92 |
| Overlapping Groups | 1.14 | 2.15 |
| SBM | 0.77 | 1.90 |
| PDE 2D Laplacian | 0.92 | 1.91 |
| Tridiag Decay | 1.14 | 2.05 |
| Known Sparse Inverse | 1.01 | 1.92 |

## 8. Conclusions

- LASSO gives a convex formulation of the sparse approximate inverse, solved with coordinate descent.
- With small candidate patterns (size 5 or less), LASSO and SPAI produce the **same** preconditioner.
- $`\ell_1`$ pruning reduces memory as scale grows (from 23% to 43%), but not computational time: setup is 1.90 to 2.18 times slower than SPAI.
- LASSO avoids ILU's fill-in, although ILU performs better on structured problems.

**Future work:** study magnitude-based prefiltering, and test larger, real-world matrices.

## Repository contents

| File | Content |
|---|---|
| `ProyectoLASSO.ipynb` | Figures ($`\ell_1`$ vs $`\ell_2`$ geometry, residual vs $`\ell_1`$ norm, ILU vs LASSO) and the full experiment |
| `Slides.pdf` | DD30 talk |

## Running it

Open the notebook in Jupyter or Google Colab. The first code cell of the experiment installs `numba`.

> [!WARNING]
> The full experiment is long and **takes a significant amount of time to run**. The figure cells at the top run quickly.

## References

1. Tibshirani, R. *Regression shrinkage and selection via the LASSO.* JRSS-B, 1996.
2. Boyd, S. P., & Vandenberghe, L. *Convex Optimization.* Cambridge University Press, 2004.
3. Osborne, M. R., Presnell, B., & Turlach, B. A. *On the LASSO and its dual.* JCGS, 2000.
4. Wright, S. J. *Coordinate Descent Algorithms.* arXiv, 2015.
5. Saad, Y., & Schultz, M. H. *GMRES.* SIAM J. Sci. Stat. Comput., 1986.
6. Grote, M. J., & Huckle, T. *Parallel preconditioning with sparse approximate inverses.* SIAM J. Sci. Comput., 1997.
7. Belloni, A., & Chernozhukov, V. *Least squares after model selection (Post-LASSO).* Bernoulli, 2013.
8. Dokmanić, I., & Gribonval, R. *Beyond Moore–Penrose, Parts I–II.* arXiv, 2017.
9. Barrett, R., et al. *Templates for the Solution of Linear Systems.* SIAM, 1994.
