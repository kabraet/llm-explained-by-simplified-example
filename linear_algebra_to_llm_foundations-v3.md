# Foundations of Linear Algebra & Neural Networks for LLM Study

This guide summarizes the core mathematical concepts connecting systems of linear equations, matrices, linear regression, and neural networks.

---

## 1. Systems of Linear Equations & Solving Methods

A system of linear equations represents multiple rules or constraints that must be satisfied simultaneously. Finding the solution means finding the exact intersection point where all equations hold true.

### Core Terminology
* **Variable ($x_1, x_2, \dots$):** The unknown values we want to solve for.
* **Coefficient:** A real number multiplied directly in front of a variable (scalar multiplication), scaling its impact (e.g., in $-2x_2$, the coefficient is $-2$; in $x_1$, there is an invisible coefficient of $1$).
* **Constant:** A standalone number not attached to a variable.
* **Linear Equation vs. Linear Function:** A linear equation (e.g., $`a_1x_1 + a_2x_2 = c`$) is a statement of equality that defines a constraint to solve for, whereas a linear function (e.g., $`f(x) = mx + b`$) is a directional rule that maps each input to a single output. Every linear function can be written as a linear equation, but vertical lines (like $`x_1 = c`$) are strictly linear equations because a single input produces infinite outputs.


### Elimination vs. Equal Values (Substitution)
1. **Elimination Method (Addition Property of Equality):** Because both sides of an equation are equal, you can add or subtract entire equations vertically to cancel out a variable.
   * *Best used when:* Equations are in standard form ($ax_1 + bx_2 = c$) with aligned variables, helping you avoid messy fractions.
2. **Equal Values Method (Transitive Property of Equality):** If $A = B$ and $A = C$, then $B = C$. You isolate the same variable in both equations and set the resulting expressions equal to each other.
   * *Best used when:* Both equations already have a variable isolated (e.g., $x_1 = 2x_2 - 1$ and $x_1 = 3x_2 - 3$).

---

## 2. Vector Spaces & Matrices

### What $\mathbb{R}$ Means: The Set of Real Numbers
The blackboard-bold symbol **$\mathbb{R}$** stands for the set of all **Real Numbers** (from the German word *Reelle Zahlen*). 
* **What Real Numbers Are:** They include every continuous number you can plot along an unbroken, infinite number line:
  * **Integers & Whole Numbers:** $\dots, -2, -1, 0, 1, 2, \dots$
  * **Fractions & Decimals (Rational Numbers):** $\frac{1}{2}, -0.75, 4.2$
  * **Irrational Numbers:** Non-repeating, infinite decimals such as $\pi \approx 3.14159\dots$ or $\sqrt{2} \approx 1.41421\dots$
* **Why $\mathbb{R}$ Matters for AI & Matrices:** Unlike discrete counting numbers, real numbers allow smooth, continuous adjustments—which is essential when machine learning models nudge weights by tiny decimal amounts during training. (By contrast, $\mathbb{R}$ excludes imaginary/complex numbers like $i = \sqrt{-1}$.)
* **Dimensions ($\mathbb{R}^n$):** Raising $\mathbb{R}$ to a power indicates how many real-number coordinates define a single point or vector:
  * $\mathbb{R}^1$ (or $\mathbb{R}$): A 1D number line; 1 coordinate: $x_1$.
  * $\mathbb{R}^2$: A 2D flat plane; 2 coordinates: $(x_1, x_2)$.
  * $\mathbb{R}^3$: 3D physical space; 3 coordinates: $(x_1, x_2, x_3)$.
  * $\mathbb{R}^n$: An $n$-dimensional vector space (an ordered list of $n$ real numbers—in LLMs, word embeddings often live in spaces like $\mathbb{R}^{4096}$).

> **Notation Note (Points vs. Vectors):** While both are defined by $`n`$ real numbers, mathematicians distinguish them visually using variable names, typography, and brackets:
>
> **Points** represent a fixed location in space. They use **uppercase, plain-text letters** (e.g., $`P, Q`$) and horizontal **parentheses**:
>
> $`P = (x_1, x_2, \dots, x_n)`$
>
> **Vectors** represent both direction and magnitude (or an ordered list of features). They use **lowercase, bold letters** in print (e.g., **v**, **x**) or an **arrow** when handwritten ($`\vec{v}`$), paired with vertical **square brackets**:
> 
> $`\vec{v} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}`$



### Matrix Structure ($\mathbb{R}^{m \times n}$)
A matrix in $\mathbb{R}^{m \times n}$ is a grid of real numbers with $m$ rows and $n$ columns.
* **Column View:** Each column is a vector in the $m$-dimensional vector space $\mathbb{R}^m$.
* **Direct Sum ($\oplus$):** $\mathbb{R}^{m \times n}$ is isomorphic to combining $n$ independent copies of $\mathbb{R}^m$:
  $$\underbrace{\mathbb{R}^m \oplus \mathbb{R}^m \oplus \dots \oplus \mathbb{R}^m}_{n \text{ copies}} \cong \mathbb{R}^{m \times n}$$

> **Direct Sum ($`\oplus`$) & Isomorphic ($`\cong`$):**
> * **Direct Sum ($`\oplus`$):** Combines smaller vector spaces into a larger space while keeping each copy completely independent—coordinates stay in their own separate slots and never mix during addition or scaling.
> * **Isomorphic ($`\cong`$):** Means two spaces share the exact same underlying structure and behavior, even if packaged differently. Here, a single $`m \times n`$ matrix behaves identically to $`n`$ independent column vectors sitting side-by-side.

### Geometric Meaning & Examples in 2D and 3D Vector Spaces

#### Example in 2D Vector Space ($`\mathbb{R}^2`$)

Consider a system of two linear equations with two variables. We can express it as a $`2 \times 2`$ **coefficient matrix** ($`\mathbb{R}^{2 \times 2}`$), expand it into a $`2 \times 3`$ **augmented matrix** ($`\mathbb{R}^{2 \times 3}`$), or write it directly as a **vector equation** (column view):

$$\begin{aligned}
\begin{aligned} x_1 - 2x_2 &= -1 \\\ -x_1 + 3x_2 &= 3 \end{aligned}
&\quad \Leftrightarrow \quad
\underbrace{\begin{bmatrix} 1 & -2 \\\ -1 & 3 \end{bmatrix}}_{\text{Coefficient } (\mathbb{R}^{2 \times 2})}
\quad \rightarrow \quad
\underbrace{\begin{bmatrix} 1 & -2 & -1 \\\ -1 & 3 & 3 \end{bmatrix}}_{\text{Augmented } (\mathbb{R}^{2 \times 3})}
&\quad \Leftrightarrow \quad
\underbrace{x_1 \begin{bmatrix} 1 \\\ -1 \end{bmatrix} + x_2 \begin{bmatrix} -2 \\\ 3 \end{bmatrix} = \begin{bmatrix} -1 \\\ 3 \end{bmatrix}}_{\text{Vector Equation (Column View)}}
\end{aligned}$$

Depending on whether you read this system horizontally or vertically, the geometry and the meaning of the solution $`(x_1, x_2) = (3, 2)`$ change completely:

* **1. Row View (Intersecting Lines):**
  * **Geometry:** Each horizontal row represents a linear equation—a **1D straight line** on a 2D coordinate grid.
  * **Solving:** Finding the single 2D point where both lines cross: $`(x_1, x_2) = (3, 2) \in \mathbb{R}^2`$.
  * <img src="images/row_view_2d.png" width="200"/>

* **2. Column View (Linear Combination of Vectors):**
  * **Geometry:** Each vertical column represents a **2D vector** in $`\mathbb{R}^2`$.
  * **Solving:** Finding the right amount of copies of each column vector ($`x_1 = 3`$ and $`x_2 = 2`$) that equals the target vector.
  * <img src="images/column_view_2d.png" alt="Column View" width="200"/>

#### Example in 3D Vector Space ($`\mathbb{R}^3`$)

Consider a system of three linear equations with three variables. We can express its variable terms as a $`3 \times 3`$ **coefficient matrix** ($`\mathbb{R}^{3 \times 3}`$), or append the constants column to form a $`3 \times 4`$ **augmented matrix** ($`\mathbb{R}^{3 \times 4}`$):

$$\begin{aligned}
3x_1 + 4x_2 + 5x_3 &= 6 \\\
4x_2 + x_3 &= 8 \\\
x_1 + 5x_2 &= 2
\end{aligned}
\quad \Leftrightarrow \quad
\underbrace{\begin{bmatrix} 3 & 4 & 5 \\\ 0 & 4 & 1 \\\ 1 & 5 & 0 \end{bmatrix}}_{\text{Coefficient } (\mathbb{R}^{3 \times 3})}
\quad \rightarrow \quad
\underbrace{\begin{bmatrix} 3 & 4 & 5 & 6 \\\ 0 & 4 & 1 & 8 \\\ 1 & 5 & 0 & 2 \end{bmatrix}}_{\text{Augmented } (\mathbb{R}^{3 \times 4})}$$

Reading this system horizontally (**Row View**) shows how the equations interact in 3D space:

* **Geometry:** Each horizontal row represents a linear equation—a **2D flat plane** (an infinite sheet) in 3D $`(x_1, x_2, x_3)`$ space. Notice how missing variables ($`x_1`$ in row 2 and $`x_3`$ in row 3) are filled with $`0`$ placeholders so every column stays aligned to its variable.
* **Solving:** The first two planes slice through each other along a straight line, and the third plane cuts across that line at the single 3D point where all three sheets meet: $`(x_1, x_2, x_3) = \left(-\frac{138}{31}, \frac{40}{31}, \frac{88}{31}\right) \in \mathbb{R}^3`$.
* <img src="images/row_view_3d.png" alt="Row View 3D" width="200"/>



#### Example in 3D Vector Space ($\mathbb{R}^3$)
In $\mathbb{R}^3$, a linear equation with three variables represents a **2D flat plane** (an infinite sheet), and a $3 \times 3$ coefficient matrix lives in $\mathbb{R}^{3 \times 3}$:

$$\begin{aligned} 3x_1 + 4x_2 + 5x_3 &= 6 \\\ 4x_2 + x_3 &= 8 \\\ x_1 + 5x_2 &= 2 \end{aligned} \quad \Longleftrightarrow \quad \left[\begin{array}{ccc|c} 3 & 4 & 5 & 6 \\\ 0 & 4 & 1 & 8 \\\ 1 & 5 & 0 & 2 \end{array}\right]$$

* **Geometry:** Each row defines a flat plane in 3D $(x_1, x_2, x_3)$ space. The first two planes slice through each other along a straight line, and the third plane cuts across that line at one exact spot.
* **Solution:** Solving the system finds the single 3D point where all three sheets meet simultaneously: **$(x_1, x_2, x_3) = \left(-\frac{138}{31}, \frac{40}{31}, \frac{88}{31}\right) \in \mathbb{R}^3$**.

---

### 3. Gaussian Elimination & Back-Substitution on Matrices

An augmented matrix drops variable names and equal signs to organize a system of equations into a clean grid, where **each row represents one equation**. 

#### The Three Elementary Row Operations
Because each row is just an equation in disguise, you can apply three specific manipulations without changing the system's underlying solution:

* **Row Swapping ($`R_i \leftrightarrow R_j`$):** Reordering equations does not change their intersection (e.g., swapping Row 1 and Row 2).
* **Row Multiplication / Scaling ($`kR_i \rightarrow R_i`$):** Multiplying an entire row by any non-zero constant scales both sides of the equation equally.
* **Row Addition / Subtraction ($`R_i \pm kR_j \rightarrow R_i`$):** Adding or subtracting a multiple of one row from another eliminates variables while preserving equality.

By combining these three moves systematically, you can solve any linear system in two phases:

#### Phase 1: Forward Elimination (Row Echelon Form)
**Goal:** Create a "staircase" of zeros below the main diagonal (top-left to down-right), working from the top row downward.

* **Position a pivot (`Row Swapping`):** Swap rows so a non-zero leading number (ideally $`1`$) sits in the top-left pivot position, which is effectively the the coefficient of the first variable in first equation.
* **Clear the column (`Row Multiplication & Subtraction`):** Scale the pivot row and subtract it from the rows below to turn every entry beneath that pivot into $`0`$.
* **Repeat:** Move diagonally down-right to the next pivot and repeat until only zeros remain below the main diagonal.

#### Phase 2: Backward Elimination / Back-Substitution (Reduced Row Echelon Form)
**Goal:** Turn diagonal pivots into $`1`$ and zero out all entries *above* the main diagonal, working from the bottom row upward.

* **Normalize pivots (`Row Multiplication`):** Divide each row by its pivot value so every diagonal entry becomes $`1`$.
* **Clear upward (`Row Multiplication & Subtraction`):** Starting from the bottom pivot, scale and subtract it from the rows above to zero out upper entries—performing the exact same arithmetic as algebraic back-substitution.
* **Read the solution:** Once the left side forms an identity matrix, read the variable values directly from the rightmost column:

$$\begin{bmatrix} 1 & 0 & 0 & x_1 \\\ 0 & 1 & 0 & x_2 \\\ 0 & 0 & 1 & x_3 \end{bmatrix}$$


### Alternative for Elimination - Equal Values Method
The alternative to the elimination method described above is the Equal Values Method (Transitive Property of Equality). This method might be more intuitive for humans, but doesn't scale as well as Elimination.

Equal Values Method is based on: If $A = B$ and $A = C$, then $B = C$. You isolate the same variable in both equations and set the resulting expressions equal to each other. Example is shown below:

* Two equations: $x_1 - 2x_2 = 1$ and $x_1 - 3x_2 = 3$
* Isolate the same variable in both equations: $x_1 = 2x_2 + 1$ and $x_1 = 3x_2 + 3$
* Combine both equations into a single one without the isolated variable: $2x_2 + 1 = 3x_2 + 3$
* Determine value of the second variable: $x_2 = 1 - 3 = -2$
* Determine value of the isolated variable: $x_1 = 2x_2 + 1 = 2 \cdot -2 + 1 = -3$

---

## 4. Applied AI Example: House Price Modeling

To see how solving a matrix translates directly to machine learning, consider a model that predicts house prices from three features—size ($\text{m}^2$), number of bedrooms, and age (years)—using unknown importance weights ($w_1, w_2, w_3$):

$$\text{Price} = (\text{Size})w_1 + (\text{Bedrooms})w_2 + (\text{Age})w_3$$

### 1. Turning Training Data into an Augmented Matrix
Suppose we train the model on three historical house sales:
* **House 1:** $100\text{ m}^2$, $2$ bedrooms, $10$ years old $\rightarrow$ Sold for **$340**
* **House 2:** $150\text{ m}^2$, $3$ bedrooms, $5$ years old $\rightarrow$ Sold for **$505**
* **House 3:** $80\text{ m}^2$, $2$ bedrooms, $20$ years old $\rightarrow$ Sold for **$260**

Each house becomes a row in a $3 \times 4$ augmented matrix:

$$\left[\begin{array}{ccc|c} 100 & 2 & 10 & 340 \\\ 150 & 3 & 5 & 505 \\\ 80 & 2 & 20 & 260 \end{array}\right]$$

### 2. Solving the Matrix (Training)
Applying Gauss-Jordan elimination reduces the matrix to Reduced Row Echelon Form:

1. **Simplify rows:** Divide $R_1$ by $2$, $R_2$ by $5$, and $R_3$ by $2$, then divide $R_1$ by $50$ to get a leading $1$:

$$\left[\begin{array}{ccc|c} 1 & 0.02 & 0.1 & 3.4 \\\ 30 & 0.6 & 1 & 101 \\\ 40 & 1 & 10 & 130 \end{array}\right]$$

2. **Eliminate first column & swap $R_2 \leftrightarrow R_3$:** Subtract $30R_1$ from $R_2$ and $40R_1$ from $R_3$, then swap rows so the diagonal pivot is non-zero:

$$\left[\begin{array}{ccc|c} 1 & 0.02 & 0.1 & 3.4 \\\ 0 & 0.2 & 6 & -6 \\\ 0 & 0 & -2 & -1 \end{array}\right]$$

3. **Normalize pivots & clear upper triangle:** Scale $R_2$ by $5$ and $R_3$ by $-\frac{1}{2}$, then eliminate upward ($R_2 - 30R_3$, $R_1 - 0.1R_3$, and $R_1 - 0.02R_2$):

$$\left[\begin{array}{ccc|c} 1 & 0 & 0 & 4.25 \\\ 0 & 1 & 0 & -45 \\\ 0 & 0 & 1 & 0.5 \end{array}\right]$$

### 3. Interpreting the Learned Weights & Overfitting
* **Learned Weights:** $w_1 = 4.25$ ($\$4.25\text{k}$ per $\text{m}^2$), $w_2 = -45$ ($-\$45\text{k}$ per bedroom), and $w_3 = 0.5$ ($+\$0.5\text{k}$ per year of age).
* **Making a Prediction:** For a new house ($120\text{ m}^2$, $3$ bedrooms, $8$ years old), the model computes $120(4.25) + 3(-45) + 8(0.5) = \$379\text{k}$.
* **Key ML Takeaway (Overfitting):** Solving an exact square system on only 3 data points forces the plane through every single point—even if that produces unrealistic weights like $-45$ per bedroom. Real AI models avoid this by training on thousands of examples using Least Squares.

---

## 5. From Matrices to Linear Regression

In Machine Learning, training a basic model means finding the optimal **weights** ($w_1, w_2, \dots, w_n$) that map input features to an accurate output prediction.

### Core Assumptions of Linear Models
1. **Constant Rate of Change (Proportionality):** Every unit increase in a feature adds the exact same amount to the output, regardless of scale.
2. **Independence:** Features do not interact with each other; their weighted effects are simply summed together.

### Handling Real-World Noisy Data (Least Squares)
When training on thousands of noisy real-world examples (more rows than unknown weights), planes do not intersect at one single point. Instead, **Ordinary Least Squares (OLS)** finds the best-fit line or plane ($\hat{y} = w_1x_1 + \dots + w_nx_n + b$) by minimizing the sum of squared errors (residuals) between actual values ($y$) and predicted values ($\hat{y}$).

* **The Normal Equation:** Squashes a tall data matrix $X$ into a solvable square matrix to find optimal weights directly:
  $$\mathbf{w} = (X^T X)^{-1} X^T \mathbf{y}$$
* **Overfitting Warning:** Solving an exact square system on too few data points can yield unrealistic weights that memorize noise rather than general trends.

---

## 6. Inside a Neural Network & Relevance to LLMs

Real-world relationships (such as language, images, and complex non-linear patterns) cannot be captured by a single flat plane. Neural networks overcome this by stacking matrices with non-linear bends.

### 1. Inside a Single Node (The Dot Product)
A single neuron takes an input vector $\mathbf{x}$ and computes a **dot product** with its personal weight vector $\mathbf{w}$, then adds a bias $b$:
$$z = \mathbf{w} \cdot \mathbf{x} + b = (w_1x_1 + w_2x_2 + \dots + w_nx_n) + b$$
* **Intuition:** The dot product acts as a **similarity/alignment detector**, collapsing two lists of numbers into a single score measuring how strongly the input matches what the node is looking for. (In LLMs, dot products are heavily used in attention mechanisms and cosine similarity to compare word embeddings.)
* **Bias ($b$):** Acts as a sensitivity threshold that shifts when the neuron activates.

### 2. Stacking Layers: Matrix Multiplication + Activation Functions
* **Layer-Wide Parallelism ($W\mathbf{x} + \mathbf{b}$):** Stacking every node's weight vector as a row in a matrix $W$ allows GPUs to compute an entire layer of neurons simultaneously in parallel.
* **Why Activation Functions Are Essential:** Without a non-linear bend between layers, multiplying two matrices together ($W_2(W_1\mathbf{x})$) collapses into a single linear matrix ($W_{\text{combined}}\mathbf{x}$), which can still only draw flat planes.
* **ReLU (Rectified Linear Unit):** Inserting a simple activation function like $\text{ReLU}(z) = \max(0, z)$ turns negative values to $0$ and leaves positive values unchanged. Alternating linear matrix transformations with non-linear "folds" allows deep networks and LLMs to approximate vastly complex patterns.

### 3. Inference vs. Training
| Phase | Purpose | Primary Math Used | What Happens |
| :--- | :--- | :--- | :--- |
| **Inference (Forward Pass)** | Make a prediction using locked-in weights | Dot products ($W\mathbf{x} + \mathbf{b}$) & activation functions | Input data flows forward through layers to generate an output. |
| **Training (Backward Pass)** | Learn and adjust the optimal weights | Calculus (gradients), Backpropagation, & Gradient Descent | Prediction errors are measured and sent backward to nudge millions of weights downhill toward minimum error. |
