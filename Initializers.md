An initializer is a function that returns a numpy array congaing values tailored to that type of initializer.

# Current initializers:
1. zeros (Returns a matrix containing all zeros)

2. ones (Returns a matrix containing all ones)

3. random (Returns a matrix containing random values between 0 and 1)

4. uniform (Creates a uniform matrix with boundaries of [-1/sqrt(n), 1/sqrt(n)])

5. xavier (Creates a gaussian distribution matrix with a mean of 0 and variance of sqrt(2/(n+m)))

6. xavier_uniform (Creates a uniform matrix with boundaries of [-sqrt(6)/sqrt(n+m), sqrt(6)/sqrt(n+m)])

7. sigmoid_uniform (Creates a uniform matrix with boundaries of [-(4 * sqrt(6))/sqrt(n+m), 4 * sqrt(6)/sqrt(n+m)])

8. relu (Creates a gaussian distribution matrix with a mean of 0 and variance of sqrt(2/m))

9. relu_uniform (Creates a uniform matrix with boundaries of [-sqrt(6/m), sqrt(6/m)])
