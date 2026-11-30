> **Errata (2026-11-30, after external review).**
> 1. Conjecture C1 is false: the architecture [2,1,2,1] at K = 4 has generic excess 1. It is the counting defect of the
>    sub-network [1,2,1] behind the width-one layer.
> 2. Conjecture C3 is false as stated: outer edges exp with inner edges log give a continuous mixing of the hidden nodes
>    that is not in the gauge group.
> 3. At K = 3 the quadratic mixing does not explain every case: [1,2,1] has excess 2 (counting defect).
> 4. A constant hidden node does not necessarily reduce the orbit dimension.
> 5. The canonical section is smooth only where the sign statistic Corr(x_j, f) is non-zero and the ordering scores are
>    distinct; with the fallback statistics the representative can jump.
> 6. The knot theorem for B-splines is a statement about functions on an interval; a finite sample needs enough
>    distinct values in every knot interval.
> 7. Operation (ii) has two forms: with fixed domain maps (coefficients change; polynomial bases, no clamping) and with
>    changed domain maps (every basis). Jacobians, ranks and covariances refer to the first.
>
> The statements below are kept as first written. The corrected text is in the supplement of the article.

> **Status (2026-11-30):** this note was produced with AI assistance and checked numerically (see the tests).

# Gauge symmetries and identifiability of KANs with polynomial and B-spline edges

Author: noether (theory). Date: 2026-11-29. Status: working note for kan-lib; not peer-reviewed.
Labels used: **[proof]**, **[proof sketch]**, **[computer-assisted proof]**, **[numerical evidence]**,
**[counterexample]**, **[conjecture]**, **[open]**, **[not verified]** (literature recalled, not checked).

---

## 0. Summary of results

| # | Statement | Status |
|---|---|---|
| R1 | $`\dim G_0 = E + 2H`$, with $`E=\sum_l n_ln_{l+1}`$ and $`H=\sum_{m=1}^{L-1}n_m`$, is correct. It requires: biases on every node, constants in the edge span, every hidden node non-constant on $`D`$, and (for (ii)) a polynomial basis with hidden ranges strictly inside the downstream clamp interval. | proof |
| R2 | **Zero excess nullity at $`\theta`$ ⇒ local identifiability modulo $`G_0`$.** Excess $`\gt 0`$ at one point is *necessary* for local non-identifiability, not sufficient. Excess $`\gt 0`$ at a *generic* point (equivalently, on an open set) certifies a continuous hidden symmetry. Zero excess says nothing about global identifiability. | proof + counterexamples |
| R3 | $`G_0`$ is **not** in general the full generic symmetry. (a) Counting defect: $`P-\dim G_0`$ exceeds the dimension of the reachable function space (e.g. $`[1,2,1]`$ with $`K\le 4`$; $`[2,6,1]`$ with $`K=4`$). (b) **Quadratic-edge defect:** for $`K=3`$, every hidden layer followed by a width-1 layer carries an extra $`O(p,q)`$ mixing symmetry of dimension $`n_m(n_m-1)/2`$. This holds generically, e.g. for every $`[d,Q,1]`$ with $`Q\ge2`$. | proof + computer-assisted proof |
| R4 | For $`K\ge4`$, every tested architecture that is not counting-defective has generic excess 0 (17 architectures of depth 2–3 at $`K=4,5`$, plus 4 width scans; exact mod-$`p`$ certificates). Example: $`[2,2,1]`$, $`[3,3,1]`$, $`[2,3,2,1]`$. Fibres are then locally $`G_0`$-orbits, and the generic fibre is a finite union of $`G_0`$-orbits. | computer-assisted proof (listed archs) / proof sketch (finiteness) |
| R5 | Depth 1: fibres = (i)-orbits. Depth 2 with one hidden node and $`\ge2`$ relevant inputs: fibres = $`G_0`$-orbits **globally**. With one relevant input, discrete non-gauge ambiguities exist (Ritt: $`T_3\circ T_2=T_2\circ T_3`$). | proof / counterexample |
| R6 | The variance share $`s_{ji}`$ is invariant under (i) and (ii), equivariant under (iii), and satisfies $`\sum_i s_{ji}=1`$. The proposed canonical gauge is a valid cross-section of $`G_0`$ on an explicit open dense set. It is a section of the **gauge** action, not of the **fibre**: on defective strata (e.g. $`K=3`$) $`s_{ji}`$ is not a function of $`f`$. | proof + numerical evidence |
| R7 | B-splines with fixed knots: kohn's knot-count stratification is correct. The continuous affine gauge of hidden node $`j`$ is 2-, 1- or 0-dimensional when its data range contains 0, 1 or $`\ge2`$ active knots. For smooth splines there are 2 near-null singular values per hidden node, scaling empirically as $`G^{-3.5}`$. | proof sketch + numerical evidence |

---

## 1. Setting, notation, assumptions

KAN of depth $`L`$, widths $`n_0,\dots,n_L`$. Layer $`l`$:

```math
x^{(l+1)}_j=\sum_{i=1}^{n_l}\varphi^{(l)}_{ji}\big(x^{(l)}_i\big)+b^{(l)}_j,\qquad
\varphi^{(l)}_{ji}(x)=\sum_{k=0}^{K-1}c^{(l)}_{jik}\,B_k\big(\mathrm{clip}(a^{(l)}_i x+\gamma^{(l)}_i,[-1,1])\big).
```

The domain map $`(a,\gamma)`$ is per input node, fixed (a buffer), and shared by all edges leaving that node. Parameters are $`\theta=(c,b)\in\mathbb R^P`$, with $`P=\sum_l n_{l+1}(n_lK+1)`$. Hidden nodes are $`x^{(m)}`$, $`1\le m\le L-1`$. $`\Phi_D(\theta)=(f_\theta(x^s))_{s\le N}\in\mathbb R^{Nn_L}`$ is the parametrisation map on the sample $`D=\{x^s\}`$.

Assumptions (stated where used):
- **A1** Bases: Legendre/Chebyshev of degree $`\le K-1`$ ($`\mathcal P_{K-1}`$: contains constants, closed under affine reparametrisation), or cubic B-splines on a uniform grid of $`G`$ intervals ($`K=G+3`$, partition of unity on $`[-1,1]`$).
- **A2 (interior)** For every hidden node, its range on $`D`$ maps strictly inside $`(-1,1)`$ under the downstream domain map. So no clamping is active on $`D`$ for hidden-to-next edges.
- **A3 (non-constant)** Every hidden node is non-constant on $`D`$.
- **A4 (data richness)** Either $`D`$ has nonempty interior, or $`D`$ is a finite sample that is unisolvent for the relevant polynomial space. Then $`f|_D`$ determines $`f`$ as a polynomial under A1+A2. Each input takes $`\ge K`$ distinct values on $`D`$.

Under A1 (polynomial) + A2, $`f_\theta`$ is a polynomial of degree $`\le (K-1)^L`$ on $`D`$, and $`\Phi_D`$ is polynomial in $`\theta`$.

## 2. The gauge group $`G_0`$ and its dimension

$`G_0`$ is generated by (i) constant redistribution, (ii) hidden-node affine maps $`x_j\mapsto\alpha x_j+\beta`$ with downstream composition by $`(x-\beta)/\alpha`$, and (iii) within-layer permutations of hidden nodes. Its identity component $`G_0^{\rm id}`$ is generated by (i) and (ii) with $`\alpha\gt 0`$. $`G_0/G_0^{\rm id}\cong\prod_m(\mathbb Z_2^{n_m}\rtimes S_{n_m})`$ (signed permutations).

**Proposition 1 (orbit tangent space).** **[proof]** Under A1 (polynomial), A2 and A3, the orbit $`G_0\cdot\theta`$ is a smooth manifold of dimension $`E+2H`$ near $`\theta`$, and its tangent space lies in $`\ker D\Phi_D(\theta)`$.

*Proof.* (i) For edge $`(j,i)`$ of layer $`l`$, the tangent is $`\delta c_{ji0}=1/B_0`$, $`\delta b_j=-1`$. These $`E`$ vectors are supported on distinct coordinates, so they are independent. (ii) At hidden node $`j`$ of layer $`m`$, write $`t=ax+\gamma`$ for the downstream map and $`p_{kj}(t)`$ for the downstream edge polynomial.
- Scale: $`\delta(c^{(m-1)}_{j\cdot\cdot},b^{(m-1)}_j)=(c^{(m-1)}_{j\cdot\cdot},b^{(m-1)}_j)`$ and $`\delta p_{kj}(t)=-(t-\gamma)p_{kj}'(t)`$, which has degree $`\le K-1`$.
- Shift: $`\delta b^{(m-1)}_j=1`$ and $`\delta p_{kj}=-a\,p'_{kj}`$.

Both preserve $`f`$ to first order, and exactly at finite $`(\alpha,\beta)`$ while A2 holds. That is why A2 is needed: $`p\circ T^{-1}\in\mathcal P_{K-1}`$ is evaluated only inside $`[-1,1]`$.

Independence modulo (i): (i) moves leave every node *function* $`x_j(\cdot)`$ unchanged. Scale changes $`x_j`$ by $`x_j`$, shift by $`1`$, and both leave other nodes' functions in the same layer unchanged. These are independent if $`\{1,x_j\}`$ are independent on $`D`$ (A3). Moves at different nodes change different node functions. $`\square`$

Exact check: the rank of the analytic gauge basis $`V_G`$ was $`E+2H`$, with $`JV_G=0`$ exactly mod $`p`$, for all 68 (architecture, $`K`$) pairs of §4.3. In float64, the relative residual $`\|JV_G\|`$ was $`\le 10^{-15}`$. **[numerical evidence]**

**Dimension count (task item 4): correct**, $`\dim G_0=E+2H`$. Variants the library must handle:

| implementation | gauge dimension |
|---|---|
| bias on every node, constant in edge span (kan-lib) | $`E+2H`$ |
| no explicit node biases | $`E-\sum_{l} n_{l+1}+2H`$ |
| extra per-edge scalar multiplier (pykan-style `scale_sp`) | $`+1`$ per edge (multiplicative redundancy) |
| residual base function (e.g. SiLU) in the edge span | (ii) no longer closed in coefficient space |
| $`L=1`$ | $`E`$ |
| B-splines, fixed knots | $`E`$ + data-dependent part, see §7.3 |
| A3 violated (constant node) | orbit dimension drops; nullity rises (see §4.4) |
| A2 violated (clamping active on hidden ranges) | (ii) broken; nullity can fall **below** $`E+2H`$ |

## 3. The parametrisation map: rank, fibres, excess

Define $`r(\theta)=\operatorname{rank}D\Phi_D(\theta)`$ and the **excess** $`e(\theta)=P-(E+2H)-r(\theta)`$. By Prop. 1, $`e\ge0`$ on $`\Theta^\circ=\{\theta:\text{A2, A3 hold}\}`$, which is open.

**Theorem 2 (Jacobian criterion).** **[proof]** Let $`\theta\in\Theta^\circ`$, with a polynomial basis.
1. If $`e(\theta)=0`$, there is a neighbourhood $`U\ni\theta`$ with $`\Phi_D^{-1}(\Phi_D(\theta))\cap U=(G_0^{\rm id}\cdot\theta)\cap U`$. This is **local identifiability modulo gauge**. Equivalently, local non-identifiability at $`\theta`$ implies $`e(\theta)\gt 0`$.
2. If $`e\gt 0`$ on an open set $`W`$, then every fibre through the dense open subset of $`W`$ where $`r`$ is maximal is a manifold of dimension $`\gt \dim G_0`$. That is a genuine continuous non-gauge symmetry. Because $`\Phi_D`$ is polynomial, $`r`$ equals its generic value $`r_{\rm gen}`$ off a proper algebraic subset. So $`e`$ evaluated at one *random* $`\theta`$ equals the generic excess with probability 1.
3. $`e(\theta)\gt 0`$ at a single point does **not** imply non-identifiability. $`e(\theta)=0`$ does **not** imply global identifiability.

*Proof.* (1) The rank is lower semicontinuous, so $`r\ge r(\theta)=P-\dim G_0`$ near $`\theta`$. Prop. 1 gives $`r\le P-\dim G_0`$ on $`\Theta^\circ`$. So $`r`$ is constant near $`\theta`$. By the constant-rank theorem, the fibre near $`\theta`$ is a connected embedded submanifold $`F`$ of dimension $`\dim G_0`$. The local orbit $`\{g\theta:g\text{ near }e\}`$ is an immersed submanifold of the same dimension contained in $`F`$, hence open in $`F`$ (invariance of domain). Shrinking $`U`$ gives equality. (2) The constant-rank theorem on the max-rank set: the fibre dimension is $`P-r_{\rm gen}\gt \dim G_0`$, while the orbits have dimension $`\dim G_0`$. (3) Counterexamples: [counterexample] the scalar map $`\theta\mapsto\theta^3`$ has rank 0 at $`0`$ yet fibre $`\{0\}`$ (a critical point of an injective map). For global failure with $`e=0`$, see the Ritt pair in §4.5: both representations have $`e=0`$, numerically verified with gap $`\gt 10^{14}`$. $`\square`$

**Proposition 3 (exact certificates).** **[proof]** Under A1+A2+A4, $`r_{\rm gen}\ge r_p(\theta_0)`$, where $`r_p`$ is the rank of $`D\Phi`$ computed mod a prime $`p`$ at an integer point $`\theta_0`$ and integer sample points. Any nonzero minor mod $`p`$ is a nonzero integer. Combined with $`r\le P-\dim G_0`$, $`r_p=P-\dim G_0`$ certifies $`e_{\rm gen}=0`$ rigorously. The monomial basis in $`t`$ can replace Legendre/Chebyshev: there is an invertible linear map per edge, so the rank is unchanged.

**Theorem 4 (generic fibres when non-defective).** **[proof sketch]** If $`e_{\rm gen}=0`$, there is a semialgebraic set $`Z\subset\Phi(\Theta^\circ)`$ with $`\dim Z\lt \dim\Phi(\Theta^\circ)`$ such that, for $`y\notin Z`$, $`\Phi^{-1}(y)`$ is a finite union of $`G_0`$-orbits.

*Sketch.* Let $`C=\{r\lt r_{\rm gen}\}`$. Stratify $`C`$ into smooth semialgebraic strata $`S`$. On each stratum $`\operatorname{rank}D(\Phi|_S)\le r_{\rm gen}-1`$, so $`\dim\Phi(S)\le r_{\rm gen}-1`$ (semialgebraic Sard). For $`y\notin Z=\Phi(C)`$, every fibre point has $`e=0`$, so by Thm 2 orbits are open in the fibre. Hence each orbit is a union of connected components of the fibre. A real algebraic set has finitely many components. Points with a constant hidden node lie in $`C`$ when $`K\ge3`$ (they have extra nullity, §4.4), so A3 holds on generic fibres. $`\square`$

Whether that finite number is **1** (global generic identifiability) is not decided by rank. See §5 and Open problem O2.

## 4. Question 1: the full symmetry group

### 4.1 What "full symmetry" means
For each $`\theta`$ the relevant object is the fibre $`\Phi_D^{-1}(\Phi_D(\theta))`$. "$`G_0`$ is the full symmetry for generic $`\theta`$" means (local version) $`e_{\rm gen}=0`$, and (global version) generic fibre $`=G_0\cdot\theta`$. Thm 2 and Thm 4 reduce the local version to one generic rank computation per architecture and $`K`$.

### 4.2 Refutation in general
- **Counting defect.** [proof] $`r\le\dim\mathcal F`$, where $`\mathcal F=\operatorname{span}\{f_\theta\}`$ is the reachable polynomial space. If $`P-\dim G_0\gt \dim\mathcal F`$ then $`e_{\rm gen}\gt 0`$. For depth 2, $`\mathcal F`$ is spanned by the monomials of $`u^k`$ ($`k\le K-1`$) with $`u`$ additive with edges in $`\mathcal P_{K-1}`$. Counted exactly: $`\dim\mathcal F=46`$ for $`(n_0,K)=(2,4)`$, 17 for $`(1,5)`$, 13 for $`(2,3)`$, 136 for $`(3,4)`$.
  Examples: $`[1,2,1]`$, $`K=4`$: $`P-G=11\gt 10`$. $`[2,6,1]`$, $`K=4`$: $`49\gt 46`$, excess 3. $`[2,7,1]`$: $`57\gt 46`$, excess 11. $`[1,3,1]`$, $`K=5`$: $`22\gt 17`$, excess 5. All match the mod-$`p`$ rank exactly.
- **$`K=2`$** (affine edges): the network is affine, so excess is generic whenever $`H\gt 0`$ with width $`\gt 1`$ (table §4.3).
- **Quadratic-edge defect ($`K=3`$), not explained by counting.** Example: $`[2,2,1]`$ has $`P-G=11\le\dim\mathcal F=13`$, yet $`e_{\rm gen}=1`$.

**Theorem 5 (quadratic downstream edges ⇒ $`O(p,q)`$ mixing).** **[proof]** Let hidden layer $`m`$ feed a layer $`m+1`$ of width 1 (node $`k`$). Suppose that on the hidden ranges every downstream edge is quadratic, $`\psi_q(y)=p_qy^2+q_qy+r_q`$ with $`p_q\neq0`$ (in the variable $`x_q`$, after the fixed domain map), and A2 holds. Put $`z_q=x_q+q_q/(2p_q)`$ and $`P=\operatorname{diag}(p_q)`$. For every $`A`$ in $`O(P)=\{A:A^{\mathsf T}PA=P\}\cong O(n_+,n_-)`$ near the identity, replace the incoming edges of layer $`m`$ by

```math
\tilde\varphi^{(m-1)}_{q i}=\sum_r A_{qr}\varphi^{(m-1)}_{ri}+\text{const},
```

and keep the downstream edges. Then $`f`$ is unchanged. If $`\{1,x_1,\dots,x_{n_m}\}`$ are linearly independent on $`D`$, the orbit tangent ($`\mathfrak{so}(P)`$, dimension $`n_m(n_m-1)/2`$) meets the $`G_0`$ tangent space trivially. So $`e\ge n_m(n_m-1)/2`$.

*Proof.* $`\sum_q\psi_q(x_q)=z^{\mathsf T}Pz+{\rm const}`$ is preserved by $`z\mapsto Az`$. The new nodes $`\tilde x=A z-{\rm const}`$ are linear combinations of additive functions of $`x^{(m-1)}`$ whose edges lie in the (linear) edge space, so they are representable. The tangent $`\delta x_q=\sum_r\Omega_{qr}z_r`$, with $`P\Omega`$ antisymmetric, changes $`x_q`$ by a combination involving $`x_r`$ ($`r\neq q`$). $`G_0`$ tangents change $`x_q`$ only within $`\operatorname{span}\{1,x_q\}`$. $`\square`$

Additional checks: symbolic check of exact invariance at finite angle (sympy, $`[2,2,1]`$, $`\theta=0.7`$; the new $`u_1`$ is not affinely related to the old one). **[proof check]** Exact excess (Thm 5 lower bound + Prop. 3 upper bound): $`K=3`$ excess $`=\sum_{m:\,n_{m+1}=1}n_m(n_m-1)/2`$ for all 17 architectures in §4.3. **[computer-assisted proof]**

**Corollary 5'.** **[proof]** With $`\ge2`$ downstream nodes, $`A`$ must preserve all $`P^{(k)}`$. For generic diagonal $`P^{(1)},P^{(2)}`$, $`A`$ commutes with $`(P^{(1)})^{-1}P^{(2)}`$, which has distinct eigenvalues, so $`A`$ is diagonal with entries $`\pm1`$: no continuous mixing. This matches $`[2,2,2]`$, $`[3,2,2]`$, $`[2,3,2]`$ having $`K=3`$ excess 0. The same mechanism appears for any $`K`$ on the stratum "downstream edges exactly quadratic, single downstream node": $`K=4`$, $`[2,2,1]`$ gives excess 1 (§4.4).

### 4.3 Certified generic excess (exact mod $`p=2^{31}-1`$, random integer $`\theta`$, $`N=P+40`$ random points)

Excess $`e_{\rm gen}=P-G-r_p`$. Exact for $`K\ge4`$ wherever it is 0. Exact for $`K=3`$ by Thm 5. For other nonzero entries $`r_p`$ is a lower bound; all nonzero $`K\ge4`$ entries are counting defects.

| arch | $`K=2`$ | $`K=3`$ | $`K=4`$ | $`K=5`$ |
|---|---|---|---|---|
| [1,1,1] | 0 | 0 | 0 | 0 |
| [1,2,1] | 1 | 2 (count) | 1 (count) | 0 |
| [2,1,1] | 0 | 0 | 0 | 0 |
| [3,1,1] | 0 | 0 | 0 | 0 |
| [2,2,1] | 2 | **1** | 0 | 0 |
| [3,2,1] | 3 | **1** | 0 | 0 |
| [2,3,1] | 4 | **3** | 0 | 0 |
| [3,3,1] | 6 | **3** | 0 | 0 |
| [4,2,1] | 4 | **1** | 0 | 0 |
| [2,2,2] | 2 | 0 | 0 | 0 |
| [3,2,2] | 2 | 0 | 0 | 0 |
| [2,3,2] | 5 | 0 | 0 | 0 |
| [2,1,1,1] | 0 | 0 | 0 | 0 |
| [2,2,1,1] | 2 | **1** | 0 | 0 |
| [2,2,2,1] | 4 | **1** | 0 | 0 |
| [3,2,2,1] | 5 | **1** | 0 | 0 |
| [2,3,2,1] | 7 | **1** | 0 | 0 |

Also: $`[3,5,1]`$, $`K=4`$: 0. $`[2,6,1]`$, $`K=4`$: 3 (count). $`[2,7,1]`$, $`K=4`$: 11 (count). $`[1,3,1]`$, $`K=5`$: 5 (count).

Float64 Legendre, data in $`[-1,1]^{n_0}`$, $`N=1500`$, rtol $`10^{-9}`$: identical excesses for $`K=3,4,5`$ on $`[2,1,1]`$, $`[2,2,1]`$, $`[3,2,1]`$, $`[2,3,1]`$, $`[2,2,2]`$ and $`[2,2,2,1]`$, with gaps $`7\times10^{12}`$–$`8\times10^{14}`$. **[numerical evidence]** This agrees with kohn's independent run ($`K=5`$, seed 3: excess 0 for $`[2,1,1]`$, $`[2,2,1]`$, $`[3,3,1]`$ and $`[2,3,2,1]`$).

### 4.4 Degenerate strata (Legendre $`K=4`$, $`[2,2,1]`$ unless noted; float64, $`N=1500`$, rtol $`10^{-9}`$, gaps $`\ge10^{11}`$) **[numerical evidence; mechanisms: proof]**

| stratum | excess | exact mechanism |
|---|---|---|
| generic | 0 | — |
| (a1) both output edges affine | 6 | $`f=a_1u_1+a_2u_2+\dots`$: only $`a_1u_1+a_2u_2`$ (one additive function) is visible |
| (a2) one output edge affine | 1 | **linear transfer**: $`a_1u_1+\psi_2(u_2)=a_1(u_1+\tfrac{\varepsilon}{a_1}u_2)+(\psi_2(u_2)-\varepsilon u_2)`$, exact; one direction per other unit |
| (a3) $`[2,2,2]`$, all layer-2 edges affine | 2 | $`GL(2)`$ mixing modulo diagonal scaling: $`n^2-n`$ |
| (a4) $`[2,3,2]`$, all layer-2 edges affine | 9 | $`GL(3)`$ mod scaling (6) + $`u\mapsto u+v\,w(x)`$, $`v\in\ker M`$, $`w`$ additive (3 new) |
| (q1) output edges exactly quadratic | 1 | Thm 5, $`O(2)`$ |
| (q2) $`[2,3,2]`$, layer-2 edges exactly quadratic | 0 | Cor. 5' (two outputs) |
| (b1) hidden node constant on $`D`$ | 3 | downstream edge seen only at one point: $`K-1`$ |
| (b2) downstream edge of node 2 constant (dead node) | 5 | $`u_2`$ invisible: $`n_0(K-1)+1-2`$ |
| (c1) duplicated node $`u_2=u_1`$ | 3 | splitting $`\psi_1\to\psi_1+\chi`$, $`\psi_2\to\psi_2-\chi`$: $`K-1`$. Proportional nodes reduce to this by (ii) |
| (d1) input $`x_2`$ entirely in clamped region | 7 | $`2(K-1)`$ constant edges + $`[1,2,1]`$, $`K=4`$ counting defect (1) |
| (d2) hidden ranges partly clamped | **−4** | (ii) broken: nullity $`=E=6\lt E+2H`$; $`\Vert JV_G\Vert _{\rm rel}=0.18`$ |
| (e1) $`x_2`$ binary | 4 | edge seen at 2 points: $`K-2`$ per edge |
| (f1) diagonal inner edges (node $`q`$ sees only $`x_q`$) | 0 | (for $`K=3`$ this point is in the Thm 5 class anyway) |
| (g1) $`N=12`$ samples | 5 | data-limited: $`r\le N`$ |

### 4.5 Polynomial-specific coincidences **[counterexamples, sympy-verified]**
1. **Ritt / Chebyshev** ($`[1,1,1]`$, $`K=4`$): $`T_3\circ T_2=T_2\circ T_3=T_6`$, and $`x(1+x)^2\circ x^2=x^2\circ x(1+x^2)`$. $`G_0`$ preserves the degree of every edge, so these are distinct $`G_0`$-orbits in one fibre. Both points have $`e=0`$ (gaps $`2.5\times10^{14}`$ and $`8\times10^{14}`$). Discrete global non-identifiability.
2. **Role exchange** ($`[1,1,1]`$, $`K=3`$): $`f=q`$ quadratic arises from $`(\varphi,\psi)=(q,\mathrm{id})`$ and from $`(x,q)`$. Two disjoint 4-dimensional orbits; both have $`e=0`$.
3. **Waring identity** ($`[2,2,1]`$, $`K=4`$): $`(x_1+x_2)^2+(x_1-x_2)^2+(x_1-x_2)^3=2(x_1^2+x_2^2)+(x_1-x_2)^3`$. Units $`\{x_1+x_2,x_1-x_2\}`$ vs $`\{x_1^2+x_2^2,x_1-x_2\}`$, both alive and not $`G_0`$-related. This requires affine inner edges (a measure-zero stratum for $`K\ge4`$).
4. **Thm 5** is itself polynomial-specific: it needs exactly quadratic downstream edges.

### 4.6 Smooth (non-polynomial) case
Mechanisms (a), (b), (c), (e) and clamping are basis-independent. Thm 5, Ritt and Waring need exact low-degree polynomials and are absent for generic smooth edges. **[conjecture C3]** For real-analytic edges with no edge affine or quadratic on its range, no dead/duplicated/proportional nodes and $`\ge2`$ relevant inputs per hidden node, fibres equal $`G_0`$-orbits. Not proved. Infinite-dimensional genericity must be defined first.

## 5. Question 2: identifiability

**Theorem 6 (depth 1).** **[proof]** $`f_j=\sum_i\varphi_{ji}(x_i)+b_j`$. The additive decomposition of a function on a box is unique up to constants ($`\partial_i f_j=\varphi_{ji}'`$). Under A4, $`\mathcal P_{K-1}`$ (or the active spline span) is unisolvent on the range of $`x_i`$. So fibres are exactly the (i)-orbits.

**Theorem 7 (depth 2, one hidden node, $`\ge2`$ relevant inputs; global).** **[proof]** Let $`f=\psi(u)`$ with $`u=\sum_i\varphi_i(x_i)+b`$ and $`f=\tilde\psi(\tilde u)`$ on a connected open $`D`$ (polynomial, or $`C^1`$ with analyticity to extend). Assume $`f`$ is non-constant and $`\varphi_i'\not\equiv0`$ for at least two $`i`$. Then $`\tilde u=\alpha u+\beta`$ and $`\tilde\psi=\psi\circ((\cdot-\beta)/\alpha)`$. So the fibre is the $`G_0`$-orbit (sign included in $`\alpha\lt 0`$).

*Proof.* $`\psi'(u)\nabla u=\tilde\psi'(\tilde u)\nabla\tilde u`$. On the open dense set where $`\nabla f\neq0`$ and $`\varphi_i',\varphi_k'\neq0`$, we get $`\tilde\varphi_i'(x_i)/\varphi_i'(x_i)=\lambda(x)=\tilde\varphi_k'(x_k)/\varphi_k'(x_k)`$. The left side depends on $`x_i`$ only and the right side on $`x_k`$ only, so both equal a constant $`\alpha\neq0`$. Irrelevant inputs get $`\tilde\varphi_i'=0`$. Analytic continuation gives $`\tilde u=\alpha u+\beta`$ on $`D`$, and then $`\tilde\psi`$ is fixed on $`\tilde u(D)`$. $`\square`$

This recovers, in our parametrisation, the single-unit result attributed to 2509.19830 (task statement, and `notes/novelty-check-2026-11-29.md`). One relevant input gives Ritt/role-exchange counterexamples (§4.5). Multiple outputs: same proof.

**Depth 2, $`Q\ge2`$ hidden nodes (the open case in 2509.19830):**
- $`K=3`$, single output: **not identifiable**, generic excess exactly $`Q(Q-1)/2`$ for the certified widths. **[proof + computer-assisted]**
- $`K=3`$, $`\ge2`$ outputs; $`K\ge4`$, any outputs, not counting-defective: **generically locally identifiable** for every certified width. The generic fibre is a finite union of $`G_0`$-orbits (Thm 4). **[computer-assisted proof / proof sketch]**
- **[conjecture C1]** For $`K\ge4`$, $`e_{\rm gen}=\max(0,P-\dim G_0-\dim\mathcal F)`$ (non-defectiveness up to counting). Evidence: 38 (architecture, $`K\ge4`$) pairs, no exception. Analogy: Alexander–Hirschowitz for Waring decompositions, where defects are rare **[not verified]**.
- **[open O2]** Number of $`G_0`$-orbits in the generic fibre for $`Q\ge2`$, $`K\ge4`$. Proof strategy: the top-degree part of $`f`$ is $`\sum_q c_q(\sum_i a_{qi}x_i^{K-1})^{K-1}`$, a Waring decomposition in $`z_i=x_i^{K-1}`$. For $`K-1\ge3`$ and linearly independent $`a_q`$ ($`Q\le n_0`$), Jennrich-type simultaneous diagonalisation identifies $`[a_q]`$ up to permutation **[proof sketch]**. Propagating to lower-degree terms is not done. Numerical route: multistart Gauss–Newton or monodromy/homotopy continuation on $`\Phi^{-1}(y)`$, then compare canonical forms.

**Depth $`\ge3`$.** Same machinery. Certified $`e_{\rm gen}=0`$ for $`[2,1,1,1]`$, $`[2,2,1,1]`$, $`[2,2,2,1]`$, $`[3,2,2,1]`$ and $`[2,3,2,1]`$ at $`K=4,5`$. At $`K=3`$ the excess is exactly the Thm 5 count, coming from every hidden layer followed by a width-1 layer, including interior bottlenecks ($`[2,2,1,1]`$). A chain of width-1 layers $`f=\psi\circ\chi\circ u`$: $`u`$ is identified by Thm 7 (applied with outer function $`\psi\circ\chi`$), but $`(\psi,\chi)`$ is a univariate polynomial decomposition, with discrete Ritt ambiguities and role exchange when one factor is affine.

**MLP roadmap.** **[not verified]**: recalled, not checked, and not used in any proof above.
- Sussmann (1992, tanh): uniqueness up to sign flips and permutations for "irreducible" nets. Our dead/duplicated/proportional strata are the KAN analogue of reducibility. The learned edges add the continuous (ii) gauge.
- Fefferman (1994): reconstruction from analytic singularities. The B-spline analogue is that knots of downstream splines create level sets $`\{x_j=\kappa\}`$ in the singular support of $`f`$ (§7.3).
- ReLU results (Phuong–Lampert; Rolnick–Kording; Grigsby et al.): positive rescaling symmetry, which is the analogue of (ii) without shifts.
- Polynomial-activation nets are known to have defective/non-identifiable cases, which is consistent with Thm 5.

A bounded garfield check is needed before any of these is cited in a paper.

## 6. Question 3: invariants and canonical section

**Theorem 9 (variance share).** **[proof]** Let $`s_{ji}=\mathrm{Cov}(\varphi_{ji}(x_i),x_j)/\mathrm{Var}(x_j)`$ under the data distribution, with $`\mathrm{Var}(x_j)\gt 0`$.
- (i) leaves $`x_j`$ and $`\varphi_{ji}+c`$ unchanged up to constants.
- (ii) at node $`j`$ maps $`\varphi_{ji}\to\alpha\varphi_{ji}+{\rm const}`$ and $`x_j\to\alpha x_j+\beta`$, so the ratio picks up $`\alpha^2/\alpha^2`$.
- (ii) at upstream node $`i`$ leaves the random variable $`\varphi_{ji}(x_i)`$ unchanged, since $`\tilde\varphi(\alpha x+\beta)=\varphi(x)`$.
- (iii) relabels.
- $`\sum_is_{ji}=\mathrm{Cov}(x_j-b_j,x_j)/\mathrm{Var}(x_j)=1`$.

$`s_{ji}`$ can be negative or exceed 1 when edges cancel. Numerically, under random $`g\in G_0`$: $`|f-f_g|\le1.4\times10^{-14}`$, $`|\sum_is_{ji}-1|\le3\times10^{-15}`$. **[numerical evidence]**

**Theorem 10 (canonical section).** **[proof]** Let $`\Theta^\star\subset\Theta^\circ`$ be the set where, for every hidden node, (a) $`\mathrm{Var}(x_j)\gt 0`$; (b) the sign statistic is nonzero; (c) the ordering scores $`\sigma_j=\sum_k\mathrm{Var}(\varphi_{kj})/\mathrm{Var}(x_k)`$ are pairwise distinct within each layer. The sign statistic is $`\mathrm{Corr}(x_j,f)`$, or $`\mu_3(x_j)`$ if that correlation vanishes. The conditions
- $`\mathbb E\varphi_{ji}=0`$ for all edges ($`E`$ conditions),
- $`\mathbb Ex_j=0`$, $`\mathrm{Var}x_j=1`$ for hidden nodes ($`2H`$),
- sign statistic $`\gt 0`$,
- $`\sigma_j`$ decreasing,

define a cross-section: each $`G_0`$-orbit in $`\Theta^\star`$ meets it in exactly one point, and the section is smooth on $`\Theta^\star`$. Proof:
- Existence: layer by layer, standardise and sign-fix nodes with (ii), sort with (iii), then centre all edges with (i).
- Uniqueness: the conditions kill (i) and (ii) up to $`\alpha=\pm1`$. The sign statistic is $`G_0`$-invariant except under the node's own sign flip, which reverses it, so the sign is fixed. $`\sigma_j`$ is $`G_0`$-invariant, so the order is fixed. The residual group is trivial.

Numerically, $`\theta`$ and $`g\theta`$ canonicalise to the same parameters and domain maps within $`1.2\times10^{-14}`$ for $`[2,2,1]`$, $`[3,3,1]`$ and $`[2,3,2,1]`$. **[numerical evidence]**

Caveats (all proved or exhibited):
1. **Domain maps.** With fixed domain maps, standardisation can push a hidden range outside $`[-1,1]`$, so (ii) is not a symmetry there (A2). The section must act on the downstream domain maps: $`a\to a/\alpha`$, $`\gamma\to\gamma-a\beta/\alpha`$. Downstream coefficients are then untouched, and the action is exact for every basis, including B-splines and clamped inputs. kohn's implementation does this.
2. **Failure modes.** $`\mathrm{Var}(x_j)\to0`$ (near-dead node: standardisation amplifies noise). $`\mathrm{Corr}(x_j,f)=\mu_3=0`$: exhibited with symmetric data, $`x_j`$ odd, downstream edge even; $`\mathrm{Corr}=-7\times10^{-18}`$, $`\mu_3=0`$. Ties or near-ties in $`\sigma_j`$: the representative jumps discontinuously, which breaks seed-to-seed comparison. Near-proportional nodes. Multiple outputs: "$`f`$" must be specified (rule: the output with the largest $`|\mathrm{Corr}|`$, ties broken by lowest index). Recommended fallback chain for the sign: $`\mathrm{Corr}(x_j,f)`$, then $`\mu_3(x_j)`$, then $`\mathrm{sign}\,\mathrm{Cov}(x_j,x^{(m-1)}_{i^*})`$ for the upstream node with largest $`|s_{ji}|`$ (already sign-fixed), then the sign of the first nonzero inner coefficient. Report all margins.
3. **Gauge section ≠ fibre section.** On defective strata, different points of one fibre have different canonical forms. Example ($`K=3`$, $`[2,2,1]`$, exact $`O(2)`$ mixing at fixed $`f`$, $`|f-\tilde f|\le2\times10^{-15}`$): output-edge shares $`(0.883,0.117)`$ at angle 0, $`(1.009,-0.009)`$ at 0.3, $`(0.831,0.169)`$ at 0.8. **[numerical evidence]** So $`s_{ji}`$ is meaningful as a property of $`f`$ only where $`e=0`$ and there are no Ritt-type ambiguities.

**Further invariants under $`G_0`$** **[proof: each is checked against (i) to (iii) as above]**:
- $`\rho_{ji}=\mathrm{Var}\varphi_{ji}/\mathrm{Var}x_j`$ and $`\mathrm{Corr}(\varphi_{ji},\varphi_{jk})`$.
- Nonlinearity index $`\nu_{ji}=1-\mathrm{Corr}^2(\varphi_{ji}(x_i),x_i)`$. This is invariant under all of $`G_0`$, signs included. It also detects strata (a) and (q): $`\nu\approx0`$ means an affine edge.
- Node sensitivity $`S_j=\mathrm{Var}(x_j)\,\mathbb E[(\partial f/\partial x_j)^2]`$, and the edge version $`\mathrm{Var}(x_i)\,\mathbb E[(\partial f/\partial x_j)^2\varphi_{ji}'(x_i)^2]`$.
- $`|\mathrm{Corr}(x_j,x^{(0)}_i)|`$ and $`|\mathrm{Corr}(x_j,f)|`$.
- The standardised edge shape $`g_{ji}(z)=(\varphi_{ji}(\mu_i+\sigma_iz)-\mathbb E\varphi_{ji})/\sigma_j`$, modulo $`\mathbb Z_2\times\mathbb Z_2`$ sign action. The canonical form is the complete invariant.

Fibre-level invariants (true functions of $`f`$) are only those computed from $`f`$ itself, e.g. Sobol or additive decompositions of $`f`$ in the inputs.

## 7. Question 4: the numerical identifiability test

### 7.1 Corrected statement
Use Thm 2 with $`J=D\Phi_D(\theta)`$ and $`G=E+2H`$:
- $`e(\theta)=0`$ **certifies local identifiability modulo gauge on the sample** (Thm 2.1). It also certifies that the architecture is generically non-defective on that function space (lower semicontinuity).
- $`e(\theta)\gt 0`$ at a trained $`\theta`$ is **not a certificate** of non-identifiability by itself. It certifies non-identifiability if it persists on a neighbourhood: same excess at small random perturbations of $`\theta`$ that keep the stratum, or at a random $`\theta`$ (generic). Single-point excess can be a critical point of $`\Phi`$.
- $`e(\theta)=0`$ does **not** certify global identifiability (Ritt pair, role exchange).
- $`e\lt 0`$ means the assumed gauge is not a symmetry at $`\theta`$: clamping is active on hidden ranges, the basis is not polynomial, or constants are missing from the span.
- Excess has three sources that must be separated: (a) data (§4.4 d1, e1, g1; inactive B-splines); (b) degenerate strata of $`\theta`$ (§4.4); (c) architecture defects (§4.2, Thm 5).

### 7.2 Recommended algorithm
1. Build $`V_G`$ ($`P\times G`$) analytically (Prop. 1 formulas). For Legendre/Chebyshev use the differentiation matrix $`\mathsf D`$ and the multiplication-by-$`t`$ matrix $`\mathsf T`$: shift $`=-a\mathsf Dc`$, scale $`=-(\mathsf T-\gamma)\mathsf Dc`$. Or use autograd JVPs of the gauge flows. Unit test: $`\|JV_G\|/(\|J\|\|V_G\|)\lesssim10^{-13}`$. A failure flags clamping or a bug.
2. Orthonormalise $`V_G`$ and form $`J_\perp=J(I-QQ^{\mathsf T})`$. Excess $`=\#\{\sigma_i(J_\perp)\le\tau\sigma_1\}-G`$. Report $`\sigma_{\min}`$ of the retained spectrum (the identifiability margin) and the gap ratio, not only the count. Use float64 and an orthonormal-on-data parametrisation (or column normalisation); rank is invariant to this, margins are not.
3. Attribute the excess. (a) Data: $`Nn_L\lt P-G`$; inputs or hidden nodes with $`\lt K`$ distinct values; fully clamped edges; inactive B-splines. (b) Strata: $`\mathrm{Var}x_j\approx0`$; $`|\mathrm{Corr}(x_j,x_k)|\approx1`$; $`\nu_{kj}\approx0`$ (affine downstream: expected excess per §4.4); downstream edges near-quadratic into a single node (expected $`n(n-1)/2`$). (c) Architecture: compare with the mod-$`p`$ generic excess (step 4). Anything left is "unexplained": return its null vectors.
4. Architecture certificate (cheap, exact): the mod-$`p`$ rank at a random integer $`\theta`$ and random $`\mathbb F_p`$ points, using the monomial basis. Pseudocode:

   ```
   choose p = 2^31-1; draw integer C, b, X uniformly in [1,p)
   forward pass mod p; reverse-mode gradients mod p -> J
   r = rank of J over F_p (Gaussian elimination with modular inverses)
   certified: e_gen <= P - G - r   (equality certified when r = P - G)
   ```

   Runtime is seconds for $`P\lesssim10^2`$. Warn the user when $`e_{\rm gen}\gt 0`$, e.g. "K=3 with a width-1 layer after a hidden layer: $`n(n-1)/2`$ hidden rotations, attributions not determined by $`f`$".

### 7.3 B-splines (fixed knots)
(i) is exact (partition of unity). (ii) is exact only when the domain maps are co-transformed (kan-lib's gauge action). In coefficient space with fixed knots:

**Theorem 11 (knot-count stratification; kohn's hypothesis).** **[proof sketch]** Let $`R_j`$ be the data range of hidden node $`j`$ in downstream $`t`$-coordinates (inside $`(-1,1)`$). Let $`\kappa_j`$ be the set of interior knots in the interior of $`R_j`$ at which some downstream edge has a nonzero jump of $`\psi'''`$ (active knots). The connected group of affine maps of $`x_j`$ that can be compensated in the fixed-knot spline span restricted to the data is:
- full affine (dimension 2) if $`\kappa_j=\emptyset`$;
- dilations about the knot (dimension 1) if $`|\kappa_j|=1`$;
- trivial if $`|\kappa_j|\ge2`$.

*Sketch.* Compensation needs $`\psi_k\circ T^{-1}`$ on $`T(R_j)`$ to be a $`C^2`$ piecewise cubic with breakpoints in the knot set. Its active breakpoints are $`T(\kappa_j)`$, and continuity in $`T`$ forces $`T(\kappa)=\kappa`$ pointwise. An affine $`T`$ fixing $`\ge2`$ points is the identity; fixing one point, it is a dilation about it. Conversely, those maps preserve $`C^2`$ piecewise-cubic structure with the same breakpoints, and the local B-splines span all such functions on the intervals meeting $`R_j`$. Domain maps are per input node, so all downstream edges of $`j`$ share the knots. Absence of *other* continuous symmetries generically is supported by rank (below), not proved.

Expected nullity $`=E+\sum_j\big[\#\text{inactive basis functions}(j)\cdot n_{m+1}+r_j\big]`$, with $`r_j\in\{2,1,0\}`$. Checks with $`G=4`$ (rtol $`10^{-9}`$, gaps $`10^{11}`$–$`10^{13}`$). **[numerical evidence]**

| arch | per hidden node (knots in range, inactive bases, $`r_j`$) | nullity | predicted |
|---|---|---|---|
| [2,1,1] | (0,3,2) | 8 | 8 |
| [2,1,1] | (1,2,1) | 6 | 6 |
| [2,1,1] | (2,1,0) | 4 | 4 |
| [2,1,1] | (3,0,0) | 3 | 3 |
| [2,2,1] | (0,3,2), (1,2,1) | 14 | 14 |
| [2,2,1] | (2,1,0), (1,2,1) | 10 | 10 |
| [2,2,2] | (0,3,2), (3,0,0) | 16 | 16 |
| [2,2,2] | (1,2,1), (1,2,1) | 18 | 18 |

This agrees with kohn's data: excess over $`E`$ of 3, 6, 9, 25 = inactive (2 per hidden node) + number of hidden nodes with exactly one knot in range. kohn's $`[2,3,2,1]`$ had a gap of only $`2\times10^3`$, so its count is not reliable.

**Approximate symmetries.** For smooth splines (least-squares fits of smooth functions; $`[2,1,1]`$, all knots in range) there are exactly $`E=3`$ zero singular values. The next two $`\sigma/\sigma_{\max}`$ are:

| $`G`$ | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 1st | $`1.1\times10^{-3}`$ | $`1.1\times10^{-3}`$ | $`2.1\times10^{-5}`$ | $`1.8\times10^{-6}`$ | $`1.6\times10^{-7}`$ |
| 2nd | $`2.5\times10^{-3}`$ | $`3.5\times10^{-3}`$ | $`1.4\times10^{-4}`$ | $`1.3\times10^{-5}`$ | $`1.2\times10^{-6}`$ |

The third stays at about $`1.4\times10^{-3}`$. The two small values track the residuals of the projected affine-gauge vectors ($`2\times10^{-7}`$ and $`5\times10^{-7}`$ at $`G=64`$). The decay is about $`2^{-3.5}`$ per grid doubling. **[numerical evidence]** For fine grids and smooth fits, a fixed rtol will eventually count these as null. Report them as "approximate gauge" and do not count them as identifiability failures.

## 8. What the library should implement
1. `gauge_basis(model)`: analytic $`V_G`$ for the coefficient-space action with fixed domain maps (polynomial bases), plus the (i)-part for splines. Unit test $`JV_G\approx0`$, and report $`e\lt 0`$ as "gauge broken (clamping or basis)".
2. `local_identifiability(model, X)`: spectrum of $`J_\perp`$. Output: excess, margin, gap, and an attribution table (data / strata / architecture / unexplained, §7.2). For B-splines, the expected gauge uses Thm 11 (knot counts and inactive bases), and the two near-null values per hidden node are reported separately.
3. `architecture_certificate(widths, K)`: exact mod-$`p`$ generic excess (Prop. 3). Hard-code the known results: $`K=2`$ affine; $`K=3`$ with width-1 successor gives $`n(n-1)/2`$; counting bound $`\dim\mathcal F`$.
4. `canonicalize`: act on domain maps (already done). Sign fallback chain and multi-output rule as in §6. Return margins: $`\min_j\mathrm{Var}x_j`$, $`\min|\mathrm{Corr}|`$, $`\min|\mu_3|`$, the minimal relative gap of $`\sigma_j`$ within each layer. Flag below tolerance.
5. Invariant attributions $`s_{ji}`$, $`\rho_{ji}`$, $`\nu_{ji}`$, $`S_j`$, always shipped with the excess diagnostic. When $`e\gt 0`$ (or $`K=3`$ with a width-1 successor), state that they are gauge-invariant but not determined by $`f`$.
6. Tests: $`[2,1,1]`$ (Thm 7: fibre = orbit), $`[2,2,1]`$ with $`K=3`$ (excess 1, $`O(2)`$ flow preserves $`f`$ to $`10^{-15}`$), $`[2,2,1]`$ with $`K=4`$ (excess 0), the Ritt pair (two $`e=0`$ representations of $`T_6`$), and the strata of §4.4 with their exact excesses.

## 9. Open problems
- **O1** Prove C1 (non-defectiveness up to counting for $`K\ge4`$), or find a defective architecture.
- **O2** Global identifiability for $`Q\ge2`$, $`K\ge4`$: is the generic fibre a single $`G_0`$-orbit? (Waring/Jennrich route, §5; numerical monodromy.)
- **O3** Smooth-case analogue (C3); B-spline global identifiability via the singular support of $`f`$ (Fefferman-type).
- **O4** Rigorous statement of "no other continuous symmetries" in Thm 11, and the $`G^{-3.5}`$ law (likely tied to the distance of $`\psi'`$ from $`S_3`$ for smooth fits).
- **O5** Quantitative identifiability: link the margin $`\sigma_{\min}(J_\perp)`$ to seed-to-seed variance of canonical forms.

## 10. Checks performed and provenance
- Exact mod-$`p`$ ranks: 68 (arch, $`K`$) pairs plus 4 width scans. Gauge-basis rank $`=G`$ and $`JV_G=0`$ exactly in all of them.
- Float64 Legendre ranks (18 cases). Degenerate strata (15 cases). B-spline stratification (8 cases). Near-symmetry scaling (5 grids).
- Sympy: $`O(2)`$ exactness, Ritt identities, Waring identity. Canonical-form uniqueness and share invariance (3 architectures). Sign-failure example.
- Limits checked: $`L=1`$ (Thm 6); $`[1,1,1]`$ and $`[2,1,1]`$ (Thm 7, table); $`K=2`$ (affine network); single output vs multiple outputs (Cor. 5').
- Scripts ran in the session scratchpad (`modp.py`, `kanf.py`, `t1`–`t7`). They are not in the repo; the algorithms are given in §7.2 and are deterministic (seeds 1–11). kohn's numbers are quoted from the coordinator's message of 2026-11-29 and were not re-run by me.
- Literature: only 2509.19830 is relied on, as summarised in the task and the novelty note. MLP references are [not verified].
