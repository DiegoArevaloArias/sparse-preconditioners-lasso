# Sparse Preconditioners via LASSO

Building sparse approximate inverse preconditioners for GMRES from a convex LASSO formulation, solved with coordinate descent.

Presented at the **30th International Conference on Domain Decomposition Methods (DD30)**, in the minisymposium *Numerical Analysis Across a Land of Diversity*, Bogotá, 2026.
Author: Diego Alejandro Arévalo Arias, Department of Mathematics, Universidad Nacional de Colombia.

📄 [Slides (PDF)](Slides.pdf)

## The problem

GMRES is the standard iterative method for large, sparse, nonsymmetric systems $Ax = b$, but it slows down badly on ill-conditioned matrices. Right preconditioning solves $AMy = b$, $x = My$, with $AM \approx I$. Since $A^{-1}$ is usually dense, we want a **sparse** $M$.

The ideal problem

$$\min_M \|AM - I\|_F^2 \quad \text{s.t.} \quad \operatorname{nnz}(M) \le K$$

is combinatorial and non-convex. Replacing the nonzero count with the entrywise $\ell_1$ norm gives a convex problem:

$$\min_M \|AM - I\|_F^2 + \alpha \|M\|_1$$

It splits by columns into $n$ independent LASSO problems, which can be solved in parallel:

$$\min_{m_i} \|Am_i - e_i\|_2^2 + \alpha \|m_i\|_1$$

## Method

- **Dual view.** The dual of each column problem is $\max_{\lambda_i} \lambda_i^\top e_i - \tfrac14\|\lambda_i\|_2^2$ s.t. $\|A^\top \lambda_i\|_\infty \le \alpha$. Only the coordinates whose correlation with the residual reaches $\alpha$ stay active, which explains the sparsity.
- **Coordinate descent.** Each coordinate update has a closed form, given by the soft-thresholding operator $z = S(A_j^\top r_j,\ \alpha/2) / (A_j^\top A_j)$, so it only costs inner products.
- **Controlled comparison with SPAI.** SPAI and LASSO use the same candidate pattern and the same least-squares refinement. Any difference comes only from the $\ell_1$ pruning.

## Experiments

- **9 matrix families:** Random Sparse, Low Rank Blocks, Overlapping Groups, SBM, 2D Laplacian (PDE), Tridiagonal Decay, Known Sparse Inverse, plus the hard cases 2D Convection-Diffusion and Ill-Scaled.
- **Baselines:** no preconditioner, Jacobi, ILU and SPAI.
- **Sizes:** $n = 1000$ (4 seeds) and $n = 3000$. $\alpha$ and $k$ are chosen by internal cross-validation.

## Results

| Matrix | Avg. pattern size $\lvert P_i\rvert$ | nnz savings vs SPAI ($n=1000$) | nnz savings ($n=3000$) |
|---|---|---|---|
| Low Rank Blocks | 12.97 | 23.0% | 42.6% |
| Random Sparse | 20.94 | 4.0% | n/a |
| Overlapping Groups | 21.56 | 0.5% | 2.0% |
| PDE 2D Laplacian | 4.88 | 0.0% | 0.0% |
| Tridiag Decay | 3.00 | 0.0% | 0.0% |

- With small candidate patterns ($\lvert P_i\rvert \le 5$), LASSO and SPAI produce the **same** preconditioner.
- $\ell_1$ pruning saves memory, and the savings grow with scale (from 23% to 43% on Low Rank Blocks).
- Setup is **1.90 to 2.18× slower** than SPAI. Solve time is mixed: 0.77 to 1.24× SPAI.
- LASSO avoids ILU's fill-in, but ILU does better on structured problems.

**Future work:** magnitude-based prefiltering, and larger, real-world matrices.

## Repository contents

| File | Content |
|---|---|
| `ProyectoLASSO.ipynb` | Figures (ℓ1 vs ℓ2 geometry, residual vs ℓ1 norm, ILU vs LASSO) and the full experiment |
| `slides.pdf` | DD30 talk |

## Running it

Open the notebook in Jupyter or Google Colab. The first cell installs `numba`.

> ⚠️ The full experiment is long and **takes a significant amount of time to run**. The figure cells at the top run quickly.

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
