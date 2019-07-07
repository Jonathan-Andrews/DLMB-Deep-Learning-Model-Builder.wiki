An initializer is a function that returns a numpy array congaing values tailored to that type of initializer.

# Current initializers:
1. zeros (Returns a matrix containing all zeros)

2. ones (Returns a matrix containing all ones)

3. random (Returns a matrix containing random values between 0 and 1)

4. uniform (Creates a uniform matrix with boundaries of <a href="https://www.codecogs.com/eqnedit.php?latex=[-\frac{1}{\sqrt{n}},&space;\frac{1}{\sqrt{n}}]" target="_blank"><img src="https://latex.codecogs.com/gif.latex?[-\frac{1}{\sqrt{n}},&space;\frac{1}{\sqrt{n}}]" title="[-\frac{1}{\sqrt{n}}, \frac{1}{\sqrt{n}}]" /></a>)

5. xavier (Creates a gaussian distribution matrix with a mean of 0 and variance of <a href="https://www.codecogs.com/eqnedit.php?latex=\sqrt{\frac{2}{n&plus;m}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\sqrt{\frac{2}{n&plus;m}}" title="\sqrt{\frac{2}{n+m}}" /></a>)

6. xavier_uniform (Creates a uniform matrix with boundaries of <a href="https://www.codecogs.com/eqnedit.php?latex=[-\frac{\sqrt{6}}{\sqrt{n&plus;m}},&space;\frac{\sqrt{6}}{\sqrt{n&plus;m}}]" target="_blank"><img src="https://latex.codecogs.com/gif.latex?[-\frac{\sqrt{6}}{\sqrt{n&plus;m}},&space;\frac{\sqrt{6}}{\sqrt{n&plus;m}}]" title="[-\frac{\sqrt{6}}{\sqrt{n+m}}, \frac{\sqrt{6}}{\sqrt{n+m}}]" /></a>)

7. sigmoid_uniform (Creates a uniform matrix with boundaries of <a href="https://www.codecogs.com/eqnedit.php?latex=[-\frac{4*\sqrt{6}}{\sqrt{n&plus;m}},&space;\frac{4*\sqrt{6}}{\sqrt{n&plus;m}}]" target="_blank"><img src="https://latex.codecogs.com/gif.latex?[-\frac{4*\sqrt{6}}{\sqrt{n&plus;m}},&space;\frac{4*\sqrt{6}}{\sqrt{n&plus;m}}]" title="[-\frac{4*\sqrt{6}}{\sqrt{n+m}}, \frac{4*\sqrt{6}}{\sqrt{n+m}}]" /></a>)

8. relu (Creates a gaussian distribution matrix with a mean of 0 and variance of <a href="https://www.codecogs.com/eqnedit.php?latex=\sqrt{\frac{2}{m}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\sqrt{\frac{2}{m}}" title="\sqrt{\frac{2}{m}}" /></a>)

9. relu_uniform (Creates a uniform matrix with boundaries of <a href="https://www.codecogs.com/eqnedit.php?latex=[-\sqrt{\frac{6}{m}},&space;\sqrt{\frac{6}{m}}]" target="_blank"><img src="https://latex.codecogs.com/gif.latex?[-\sqrt{\frac{6}{m}},&space;\sqrt{\frac{6}{m}}]" title="[-\sqrt{\frac{6}{m}}, \sqrt{\frac{6}{m}}]" /></a>)
