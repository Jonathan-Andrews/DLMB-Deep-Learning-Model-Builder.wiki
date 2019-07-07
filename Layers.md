A layer is a interpretation of a cell in the brain. There are many different types of layers that each specializes in different types of data.

# Current layers:
1. Dense (This is one of the most simple layers, it takes in an input, applies some math and returns an output)

   Arguments:

       1. layer_dim (Takes a tuple of len 2 as the argument, 1st is number of nodes in the layer, 2nd is number of inputs)

       2. activation (A mathematical function that shapes the output of the layer. A common function is ReLU)

       3. weight_initializer (A initialization type for the node weights. Default is random)

       4. weight_regularizer (A regularizer type for the node weights. Default is L0)

       5. bias_initializer (A initialization type for the bias weights. Default is random)

       6. bias_regularizer (A regularizer type for the bias weights. Default is L0)

       7. bias_type (Specifies the bias type. Default is per_node)

2. Batchnorm (Sometimes the data being passed through each layer can get really big, this layer normlaizes the data and learns what range is best)

   Arguments:

       1. beta_initializer (A initialization type for the beta variable. Default is random)

       2. beta_regularizer (A regularizer type for the beta variable. Default is L0)

       3. gamma_initializer (A initialization type for the gamma variable. Default is random)

       4. gamma_regularizer (A regularizer type for the gamma variable. Default is L0)

       5. epsilon (A small number used in calculations. Default is 1.0e-8)

3. Dropout (This layer simplifies the network by randomly deleting nodes in the layer before it.

   Arguments:

       1. keep_prob (a number between 0 and 1. this number signifies the percent of nodes you want to keep. default is 0.5)

# Layers coming soon:
1. RNN (A layer like the Dense layer but implements memory. Good for data where order matters)

2. LSTM (An improved version of the RNN layer)

3. GRU (Another improved version of the RNN layer)

4. Conv (Scans a large piece of data with few weights. Used mainly for images)