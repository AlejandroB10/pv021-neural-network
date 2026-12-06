public class Network {
  double[][] weights; 
  int[] layerSizes;

  // TODO field: the outputs of every layer, one array per layer of neurons.
  //   outputs[0] = the input x, outputs[1] = hidden layer (y3, y4),
  //   outputs[2] = output layer (y5). Same "list of arrays" type as weights.
  double[][] outputs;

  // Gradients dE/dw, same shape as weights: gradients[l][k] belongs to weights[l][k].
  double[][] gradients;

  // dE/dy of every neuron of every layer, same shape as outputs.
  double[][] dEdy;

  // Momentum (slide 122): the previous step dw(t-1), same shape as weights.
  // Created full of zeros, which is dw(-1) = 0.
  double[][] deltaW;

  // false (default): logistic everywhere + squared error   (note 14, XOR).
  // true:  ReLU hidden layers + softmax output + cross-entropy (Fashion-MNIST).
  boolean classifier;

  // new Network(true, 784, 128, 10) -> classifier network.
  public Network(boolean classifier, int... layerSizes) {
    this(layerSizes);
    this.classifier = classifier;
  }

   public Network (int... layerSizes) {
    this.layerSizes = layerSizes;
    weights = new double[layerSizes.length - 1][];

    // TODO: create the outputs list here, ONCE (reused by every forward call).
    //   1. How many arrays? One per layer of neurons (not length - 1).
    outputs = new double[layerSizes.length][];
    //   2. For each layer l, create outputs[l] with room for layerSizes[l] values.
    for (int l = 0; l < layerSizes.length; l++) {
      outputs[l] = new double[layerSizes[l]];
    }

    // One gradient array per weight matrix, created ONCE like outputs.
    gradients = new double[layerSizes.length - 1][];
    //   For each matrix l: rows = layerSizes[l + 1], columns = layerSizes[l] + 1.
    for (int l = 0; l < layerSizes.length - 1; l++) {
      gradients[l] = new double[layerSizes[l + 1] * (layerSizes[l] + 1)];
    }

    // deltaW: same shape as gradients, starts at 0 = dw(-1) (note 20).
    deltaW = new double[layerSizes.length - 1][];
    for (int l = 0; l < layerSizes.length - 1; l++) {
      deltaW[l] = new double[layerSizes[l + 1] * (layerSizes[l] + 1)];
    }

    // dEdy: one array per layer of neurons, like outputs.
    dEdy = new double[layerSizes.length][];
    for (int l = 0; l < layerSizes.length; l++) {
      dEdy[l] = new double[layerSizes[l]];
    }
  }
  
  public void setWeights(int layer, double[] weights) {
    this.weights[layer] = weights;
  }

  // initHe(rnd): He initialisation (slide 140) for the classifier.
  //   weights w_ji ~ N(0, 2/n) with n = layerSizes[l] (inputs of each neuron),
  //   biases (column 0 of every row) = 0 (note 21).
  public void initHe(java.util.Random rnd) {

    // STEP 1. Loop over the matrices l. Compute n and the std = Math.sqrt(2.0 / n),
    //   and create weights[l] with nOut * (nIn + 1) cells (new arrays start at 0).
    for (int l = 0; l < weights.length; l++) {
      int nIn = layerSizes[l];
      int nOut = layerSizes[l + 1];
      double std = Math.sqrt(2.0 / nIn);          // N(0, 2/n) is written with the variance
      weights[l] = new double[nOut * (nIn + 1)];  // rows = neurons, columns = bias + inputs

      // STEP 2. For every neuron j and input i, put rnd.nextGaussian() * std
      //   at index j * (nIn + 1) + (i + 1). The biases (column 0) stay at 0.
      for (int j = 0; j < nOut; j++) {
        for (int i = 0; i < nIn; i++) {
          weights[l][j * (nIn + 1) + (i + 1)] = rnd.nextGaussian() * std;
        }
      }
    }
  }
  
  // TODO signature: the test calls  double[] out = net.forward(new double[]{0.5, 1});
  //   so it must receive a double[] (the input x) and return a double[].
  public double[] forward(double[] x) {

    // STEP 1. Copy the input x into outputs[0] (value by value, do not
    //   replace the array: it was created once in the constructor).
    for (int i = 0; i < x.length; i++) {
      outputs[0][i] = x[i];
    }

    // STEP 2. Loop over the weight matrices: l goes from 0 to weights.length - 1.
    //   Matrix l reads from outputs[l] and writes into outputs[l + 1].
    for (int l = 0; l < weights.length; l++) {

      // STEP 2a. Before the inner loops, compute the sizes of this layer:
      //   nIn  = number of inputs of the layer  = layerSizes[l]
      //   nOut = number of neurons of the layer = layerSizes[l + 1]
      int nIn = layerSizes[l];
      int nOut = layerSizes[l + 1];

      // STEP 3. Loop over the neurons of this layer: j goes from 0 to nOut - 1.
      for (int j = 0; j < nOut; j++) {

        // STEP 3a. Start the potential xi with the bias:
        //   bias = column 0 of row j  ->  index j * (nIn + 1) + 0, times 1.
        double xi = weights[l][j * (nIn + 1)];

        // STEP 3b. Loop over the real inputs: i goes from 0 to nIn - 1.
        //   Input i sits in column i + 1 (column 0 is the bias), so its weight
        //   is at index j * (nIn + 1) + (i + 1). Add  weight * outputs[l][i]  to xi.
        for (int i = 0; i < nIn; i++) {
          xi += weights[l][j * (nIn + 1) + (i + 1)] * outputs[l][i];
        }

        // STEP 3c. The sum is complete: apply the logistic function
        //   sigma(xi) = 1 / (1 + e^(-xi))   (use Math.exp)
        //   and store it as the output of neuron j: outputs[l + 1][j].
        //   Softmax output (classifier): store the raw potential xi now,
        //   the whole layer is turned into softmax after the loop over j.
        if (classifier && l == weights.length - 1) {
          outputs[l + 1][j] = xi;
        } else if (classifier) {
          // Hidden layer of a classifier: ReLU, sigma(xi) = max{0, xi} (slide 139).
          outputs[l + 1][j] = Math.max(0, xi);
        } else {
          outputs[l + 1][j] = 1.0 / (1.0 + Math.exp(-xi));
        }

      } // end of the loop over neurons j

      // STEP 3d. Softmax (classifier, output layer only), slide 99:
      //   y_i = e^(xi_i) / sum_{j in Y} e^(xi_j).  outputs[l + 1] holds the raw xi here.
      if (classifier && l == weights.length - 1) {

        // (a) Find the largest xi of the layer (max).
        double max = outputs[l + 1][0];
        for (int j = 1; j < nOut; j++) {
          if (outputs[l + 1][j] > max) {
            max = outputs[l + 1][j];
          }
        }

        // (b) Replace every xi by e^(xi - max) and add it to a sum.
        //     Subtracting max changes nothing (it cancels in the fraction)
        //     but keeps Math.exp from overflowing to Infinity.
        double sum = 0;
        for (int j = 0; j < nOut; j++) {
          outputs[l + 1][j] = Math.exp(outputs[l + 1][j] - max);
          sum += outputs[l + 1][j];
        }

        // (c) Divide every value by the sum, so the layer adds up to 1.
        for (int j = 0; j < nOut; j++) {
          outputs[l + 1][j] /= sum;
        }

      }
    } // end of the loop over matrices l

    // STEP 4. Return the last layer's outputs: outputs[layerSizes.length - 1].
    return outputs[layerSizes.length - 1];
  }

  // backward(d): d is the desired output. Call it right after forward(x),
  // because it reads the outputs that forward stored. Fills gradients[][].
  public void backward(double[] d) {

    // STEP 1. Output layer: dE/dy_j = y_j - d_j   (from E = 1/2 * sum (y_j - d_j)^2)
    //   Needs a place to store dE/dy for every neuron of every layer
    //   (same shape as outputs).
    for (int j = 0; j < layerSizes[layerSizes.length - 1]; j++) {
      dEdy[layerSizes.length - 1][j] = outputs[layerSizes.length - 1][j] - d[j];
    }

    // STEP 2. Loop over the weight matrices BACKWARDS: l from weights.length - 1 down to 0.
    //   Matrix l connects layer l (inputs) with layer l + 1 (neurons j).
    for (int l = weights.length - 1; l >= 0; l--) {
      int nIn = layerSizes[l];
      int nOut = layerSizes[l + 1];

      // Reset the blame of layer l before accumulating into it with +=.
      for (int i = 0; i < nIn; i++) {
        dEdy[l][i] = 0;
      }

      for (int j = 0; j < nOut; j++) {
        // g = dE/dxi_j = dE/dy_j * sigma'(xi_j), with sigma' = y(1 - y).
        double g;
        if (classifier && l == weights.length - 1) {
          // Softmax + cross-entropy output: dE_k/dxi_i = y_i - d_ki (note 15), already in dEdy by STEP 1.
          g = dEdy[l + 1][j];
        } else if (classifier) {
          // ReLU hidden: sigma' = 1 if y > 0 (same as xi > 0), else 0.
          g = dEdy[l + 1][j] * (outputs[l + 1][j] > 0 ? 1 : 0);
        } else {
          g = dEdy[l + 1][j] * outputs[l + 1][j] * (1 - outputs[l + 1][j]);
        }

        // Bias gradient: column 0 of row j, its input is the constant 1.
        gradients[l][j * (nIn + 1)] += g * 1;

        for (int i = 0; i < nIn; i++) {
          // Weight gradient: dE/dw_ji = g * y_i (same cell as the weight).
          gradients[l][j * (nIn + 1) + (i + 1)] += g * outputs[l][i];
          // Blame passed back to input i, summed over every neuron j: dE/dy_i += g * w_ji.
          dEdy[l][i] += g * weights[l][j * (nIn + 1) + (i + 1)];

        } // end of the loop over inputs i

      } // end of the loop over neurons j
    } // end of the loop over matrices l (backwards)

      // STEP 3. For each neuron j of layer l + 1:
      //   g = dE/dy_j * y_j * (1 - y_j)        (sigma' = y(1 - y), lambda = 1)

        // STEP 3a. Bias gradient (column 0):  dE/dw_j0 = g * 1

        // STEP 3b. For each input i (column i + 1):
        //   dE/dw_ji = g * y_i                         -> gradients[l][...]
        //   blame passed back: dE/dy_i += g * w_ji     (sum over all j)
  }

  // error(x, d): E_k = 1/2 * sum over output neurons j of (y_j - d_j)^2.
  // Runs forward(x) itself, so it changes outputs (but not weights or gradients).
  public double error(double[] x, double[] d) {

    // STEP 1. Run the forward pass and keep the returned output layer y.
    double[] y = forward(x);

    // Classifier: cross-entropy E_k = -sum_{i in Y} d_ki * log(y_i)  (slide 99, without 1/p).
    if (classifier) {
      double ce = 0;
      for (int i = 0; i < y.length; i++) {
        ce -= d[i] * Math.log(y[i]);
      }
      return ce;
    }

    // STEP 2. Start a sum at 0 and, for every output j, add (y_j - d_j)^2.
    double sum = 0;
    for (int j = 0; j < y.length; j++) {
      double diff = y[j] - d[j];
      sum += diff * diff;
    }

    // STEP 3. Return half of the sum.
    return sum / 2;
  }

  // update(eps): one gradient descent step, w <- w - eps * dE/dw.
  // Plain SGD = momentum with alpha = 0 (the old tests keep calling this one).
  public void update(double eps) {
    update(eps, 0);
  }

  // update(eps, alpha): one step with momentum (slide 122).
  //   dw(t) = -eps * dE/dw + alpha * dw(t-1),   w(t+1) = w(t) + dw(t)
  // Call it after backward(d), because it reads the gradients backward stored.
  public void update(double eps, double alpha) {

    // STEP 1. Loop over the weight matrices: l from 0 to weights.length - 1.
    for (int l = 0; l < weights.length; l++) {

      // STEP 2. Loop over every cell k of matrix l (k from 0 to weights[l].length - 1).
      //   Momentum: compute dw from the gradient and the previous step deltaW[l][k],
      //   add it to the weight, and keep it in deltaW[l][k] for the next update.
      for (int k = 0; k < weights[l].length; k++) {
        double dw = -eps * gradients[l][k] + alpha * deltaW[l][k];   // dw(t), slide 122
        weights[l][k] += dw;                                         // w(t+1) = w(t) + dw(t)
        deltaW[l][k] = dw;                                           // remembered for the next step
        // Gradient consumed: reset it so the next backward calls start a new sum.
        gradients[l][k] = 0;
      }

    } // end of the loop over matrices l
  }
}