# Linear Algebra

## **Linear Algebra Intuitions**

Linearly independent vectors are the ones that add new information to the matrix because they are not related to the others. If a vector or feature can be reproduced with the others then it adds redundancy and it harms the matrix

Basis vectors are basically i,j,k.

Gram–Schmidt creates a clean coordinated axes for the space in which the vectors exist, w/o necessarily pointing to IJK, since they keep the vector space direction and not the standard coordinate axis

## **Vectors Matrices & operations**

In broadcasting, lets array operations behave as if the smaller array were repeated, meaning it stretches the array into the subsequent rows w/o materializing it in memory, and allowing to Bias the whole matriz

On a neural netowrk, matrix of weights is basically what we use to compute from the input vector into the neurons in the hidden layer, but the 4x3 weigth matrix or 2x4 is the weights representing the connections between layers, the neuron itself (in this example) is one scalar in the z1 or z2

There is a convention that is vectors x row where:

W1 = 4 rows = 4 neurons, 3 columns = 3 inputs

X = 3x1 (input)

Z1  = 4x1 (first activation layer

## **Matrix Transformations**

Matrices are transformation machines that rotate, stretch, reflect and scale 2D and 3D ponits, therefore they can be chained to create composed effects and the order in which we apply of course matters. It all happens inside matrix multiplication

An Eigenvector its the special direction in which the matrix does not deeviate outside the direction of the vector itself, an eigenvlaue is the scalar we use to understand how much does the vector stretch, shrink or revert

We use lambda to represent the eigenvalue, and basically if it is gte than one then it stretches, between 0 and 1 it shrinks, equal to 1 remains the same

less than 0 it scales and reverts, equal to 0 it collapses

Eigendecomposition is basically finding the coordinate system in which a matrix becomes easier to handle by becoming pure stretch if looking at ther eigendirections, basicaly, we switch coordinates, we transform the input in its eigendirections, and then we take it back tio the original form through:

A = V @ D @ V^(-1)

where V is a matrix whose columns are eigenvectors

D is a diagonal matrix of eigenvalues

and then there is the inverse of V1

x  
│  
▼  
V⁻¹x      expresar x usando eigenvectors  
│  
▼  
DV⁻¹x     escalar cada eigen-dirección  
│  
▼  
VDV⁻¹x    regresar a las coordenadas originales

The covariance matrix is basically as it sounds, how much does each of their feasutres vary together, in the diagonal we have the original variance of each matrix, while on the opther points we have how mach do they change together

C = \[ variación de x       movimiento conjunto \]  
   \[ movimiento conjunto  variación de y      \]

Principal component analysis its basically understanding where is the basic covariance, where is the main directions of a matrix and the importance of their eigenvalues, and then keeping the top of them.

It is often used as a way of reducing dimensions, compressing envedings, and removing noise and redundance