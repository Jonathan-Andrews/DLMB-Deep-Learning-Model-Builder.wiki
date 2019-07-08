# DLMB setup
Their are 4 main steps to successfully build and use a neural-net model with DLMB 

# Step 1 - Chose a model type and the layers you will use
At the moment dlmb has 1 model type (Sequential: A linear stack of layers), and 3 layers (Dense, Batchnorm, Dropout).
Here is a little sample to building a simple neural-net

``` Python
from dlmb.models.sequential import Sequential
from dlmb.layers.dense import Dense

# The Sequential model takes an array of layers as an input
model = Sequential([
                       Dense(layer_dim=(number_of_nodes, number_of_input_features), activation="ReLU")
                  ])

# However you can optionally add layers to the model using the add function
model.add(Dense(layer_dim=(number_of_nodes, number_of_input_features), activation="Softmax"))
```

# Step 2 - Building the model
Before using the model to make predictions on data or before training the network, you must first call the model's build function and you can specify any extra data like a loss function or an optimizer

``` Python
# Remember that these arguments are optional 
model.build(loss_function="Crossentropy", optimizer="Adam")
```

# Step 3 - Train the neural-net model
Before you can start making predictions on data with the model you first need to train the model so it can learn the patterns in data for later use. 

To prepare training data for the model you should have as many training samples as needed in a numpy array. Your numpy array should be a (Number of training samples, Number of input features) sized array. Number of input features is simply how much data you will pass thought the network to make a prediction.

You will also need to prepare a correct lables array. This will tell the model what it's outputs should be. The numpy array should have a size of (Number of training samples, Number of output possibilities) sized array. 

If you don't have any knowledge on numpy arrays then I suggest you look up a simple tutorial on how to use them.

``` Python
model.train(train_data, correct_labels, epochs=100, batch_size=1)
# Epochs is how many times you want the model to go trough the entire data set
# Batch size allows you to split the data up for faster training or for more precise training depending on how many samples you have
```

# Step 4 - Using your model
Now that you've trained your model on some data and now that it's learnt certain patterns within the data, you can use the model to make predictions on new types of data.

``` Python 
# predict() returns an array of size (Number of data samples, Number of output nodes) numpy array 
prediction = model.predict(new_data)
```

# Step 5 - Saving and loading your model
To be able to use your model again without having to retrain it you can call the models save() and load() functions. To save your model to a file type

``` Python
model.save("file_location/file_name.json")
```

The same goes for the load() function

``` Python
# First you have to create an instance of a model type and then you can load the model.
# Once you've loaded the model from the file it's been stored in you have to call the build() function.
model = Sequential()
model.load("file_location/file_name.json")
model.build()
```

# Putting it all together
This sample code is going to use some stuff we haven't covered yet, but don't worry about that because I will explain it all later.

``` Python
import tensorflow as tf
import numpy as np

from models.sequential import Sequential
from layers.dense import Dense
from layers.batchnorm import Batchnorm

# Get the data from tensorflow
# mnist is a data set of 60000 different 28*28 hand written digit images
# The hand written digits range from 0 - 9
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Set the shapes
# The data set originally comes in a (60000, 28, 28) sized array, where each 28 is either the rows or columns of the image
x_train = x_train.reshape((60000, 784))
x_test = x_test.reshape((10000, 784))

# Turn y_train into a one hot vector for softmax and crossentropy
# A one hot vector is a array filled with zeros except for a one in the index of the number in the array
# Example:
# [2, 4]
#   0  1  2  3  4    0  1  2  3  4
# [[0, 0, 1, 0, 0], [0, 0, 0, 0, 1]] (The first 0 in each array is the zeroth index)
y_train = np.eye(np.max(y_train) + 1)[y_train]

# Normalize X
# We normalize the data to help the model learn better. 
# A pixel in the image has a value ranging from 0 - 255, so dividing by 255 normalizes the data between 0 and 1
x_train = x_train / 255
x_test = x_test / 255

# Build the neural net model
model = Sequential()
model.add(Dense(layer_dim=(128, 784), activation="ReLU")) # for the layer_dim we want 128 nodes and 784 inputs (each pixel on the image)
model.add(Batchnorm())

model.add(Dense(layer_dim=(128, 128), activation="ReLU"))
model.add(Batchnorm())

model.add(Dense(layer_dim=(32, 128), activation="ReLU"))
model.add(Batchnorm())

model.add(Dense(layer_dim=(10, 32), activation="Softmax")) # We have 10 nodes in the layer for each number from 0 - 9

# Build the model
model.build(loss_function="Crossentropy", optimizer="Adam") 
# Crossentropy is a good loss function when you have more than 2 outputs
# Adam is one of the most popular optimizers

# Train the model
# We go through the data 10 times and split the 60000 samples into 1000 sized batches leaving 60 samples
model.train(x_train, y_train, epochs=10, batch_size=1000) 

# We now save the model to a file so we can use it again late
model.save("./mnist_dlmb_model.json")

# Check how many predictions the model got right
predictions = model.predict(x_test) # We ask the model to make predictions on data it hasn't seen before

correct = 0
for i in range(len(predictions)):
	guess = np.where(predictions[i] == np.max(predictions[i]))
	if guess[0] == y_test[i]: # We then compare the models output to the correct output
		correct += 1

print(f"{correct} out of 10000")
# This model has an average of 9698 correct out of 10000 samples, which means it got 96.98% correct
```