/**
 * Fully connected feedforward network trained with backpropagation.
 *
 * <p>The network runs in one of two modes:
 * <ul>
 *   <li>{@code classifier = false}: logistic sigmoid in every layer and squared
 *       error. Used for the small hand-checked networks and for XOR.</li>
 *   <li>{@code classifier = true}: ReLU in the hidden layers, softmax in the output
 *       layer and cross-entropy error. Used for Fashion-MNIST.</li>
 * </ul>
 *
 * <p>Weight layout: matrix {@code l} connects layer {@code l} (inputs) to layer
 * {@code l + 1} (neurons). It is stored row-major in one flat array, one row per
 * neuron {@code j}. Column 0 holds the bias and column {@code i + 1} the weight
 * of input {@code i}, so the weight w_ji sits at {@code j * (nIn + 1) + (i + 1)}.
 *
 * <p>Typical use for one minibatch: call {@link #forward} and {@link #backward}
 * for every example (gradients add up), then {@link #update} once.
 *
 * @author Alejandro Rafael Bordón Duarte (UČO 596461)
 * @author Héctor Balbastre Aparisi (UČO 596434)
 */
public class Network {

  /** Neurons per layer, input layer first. */
  int[] layerSizes;

  /** One flat weight matrix per pair of consecutive layers (layout in the class comment). */
  double[][] weights;

  /** Outputs y of every layer; {@code outputs[0]} is the input x. Written by {@link #forward}. */
  double[][] outputs;

  /** Accumulated dE/dw, same shape as {@code weights}. Filled by {@link #backward}, cleared by {@link #update}. */
  double[][] gradients;

  /** dE/dy of every neuron, same shape as {@code outputs}. Working memory of {@link #backward}. */
  double[][] dEdy;

  /** Previous momentum step dw(t-1), same shape as {@code weights}; starts at 0, i.e. dw(-1) = 0. */
  double[][] deltaW;

  /** Selects the mode described in the class comment. */
  boolean classifier;

  /**
   * Creates a network in the given mode, e.g. {@code new Network(true, 784, 128, 10)}.
   * The weights stay unset until {@link #initHe} or {@link #setWeights} is called.
   *
   * @param classifier true for ReLU + softmax + cross-entropy, false for sigmoid + squared error
   * @param layerSizes neurons per layer, input layer first
   */
  public Network(boolean classifier, int... layerSizes) {
    this(layerSizes);
    this.classifier = classifier;
  }

  /**
   * Creates a sigmoid network with squared error.
   *
   * @param layerSizes neurons per layer, input layer first
   */
  public Network(int... layerSizes) {
    this.layerSizes = layerSizes;
    weights = new double[layerSizes.length - 1][];

    // All working arrays are allocated once here and reused by every call.
    outputs = new double[layerSizes.length][];
    dEdy = new double[layerSizes.length][];
    for (int l = 0; l < layerSizes.length; l++) {
      outputs[l] = new double[layerSizes[l]];
      dEdy[l] = new double[layerSizes[l]];
    }

    gradients = new double[layerSizes.length - 1][];
    deltaW = new double[layerSizes.length - 1][];
    for (int l = 0; l < layerSizes.length - 1; l++) {
      int cells = layerSizes[l + 1] * (layerSizes[l] + 1);   // rows = neurons, columns = bias + inputs
      gradients[l] = new double[cells];
      deltaW[l] = new double[cells];
    }
  }

  /**
   * Sets matrix {@code layer} directly. Used by the tests to load known weights.
   *
   * @param layer   index of the weight matrix
   * @param weights flat row-major array, bias in column 0 of each row
   */
  public void setWeights(int layer, double[] weights) {
    this.weights[layer] = weights;
  }

  /**
   * He initialisation (slide 140): every weight w_ji is drawn from N(0, 2/n),
   * where n is the number of inputs of the neuron. Biases start at 0.
   *
   * @param rnd source of randomness (seeded by the caller for reproducibility)
   */
  public void initHe(java.util.Random rnd) {
    for (int l = 0; l < weights.length; l++) {
      int nIn = layerSizes[l];
      int nOut = layerSizes[l + 1];
      double std = Math.sqrt(2.0 / nIn);          // N(0, 2/n) is given by its variance
      weights[l] = new double[nOut * (nIn + 1)];  // a new array is all zeros, so biases are 0
      for (int j = 0; j < nOut; j++) {
        for (int i = 0; i < nIn; i++) {
          weights[l][j * (nIn + 1) + (i + 1)] = rnd.nextGaussian() * std;
        }
      }
    }
  }

  /**
   * Forward pass: computes the output of every layer and stores it in {@code outputs}.
   *
   * @param x input vector, length {@code layerSizes[0]}
   * @return the output layer (the internal array, overwritten by the next call)
   */
  public double[] forward(double[] x) {
    // Copy value by value: outputs[0] is reused, never replaced.
    for (int i = 0; i < x.length; i++) {
      outputs[0][i] = x[i];
    }

    for (int l = 0; l < weights.length; l++) {
      int nIn = layerSizes[l];
      int nOut = layerSizes[l + 1];
      boolean softmaxLayer = classifier && l == weights.length - 1;

      for (int j = 0; j < nOut; j++) {
        // Potential xi_j = bias + sum_i w_ji * y_i.
        double xi = weights[l][j * (nIn + 1)];
        for (int i = 0; i < nIn; i++) {
          xi += weights[l][j * (nIn + 1) + (i + 1)] * outputs[l][i];
        }

        if (softmaxLayer) {
          outputs[l + 1][j] = xi;                           // raw potential, softmax is applied below
        } else if (classifier) {
          outputs[l + 1][j] = Math.max(0, xi);              // ReLU (slide 139)
        } else {
          outputs[l + 1][j] = 1.0 / (1.0 + Math.exp(-xi));  // logistic sigmoid
        }
      }

      if (softmaxLayer) {
        softmax(outputs[l + 1]);
      }
    }

    return outputs[layerSizes.length - 1];
  }

  /**
   * Replaces the potentials in {@code v} by y_i = e^(xi_i) / sum_j e^(xi_j) (slide 99).
   * The largest potential is subtracted first. It cancels out in the fraction,
   * and it keeps {@code Math.exp} from overflowing to infinity.
   */
  private static void softmax(double[] v) {
    double max = v[0];
    for (int j = 1; j < v.length; j++) {
      if (v[j] > max) {
        max = v[j];
      }
    }

    double sum = 0;
    for (int j = 0; j < v.length; j++) {
      v[j] = Math.exp(v[j] - max);
      sum += v[j];
    }

    for (int j = 0; j < v.length; j++) {
      v[j] /= sum;
    }
  }

  /**
   * Backward pass for one example: adds dE_k/dw to {@code gradients}.
   * Must run right after {@link #forward} on the same example, because it reads
   * the stored outputs. Gradients accumulate (+=) until {@link #update} clears them.
   *
   * @param d desired output (one-hot vector in classifier mode)
   */
  public void backward(double[] d) {
    // Output layer: dE/dy_j = y_j - d_j. In classifier mode this value is already
    // dE/dxi_j for softmax + cross-entropy (y_i - d_ki, see note 15).
    int last = layerSizes.length - 1;
    for (int j = 0; j < layerSizes[last]; j++) {
      dEdy[last][j] = outputs[last][j] - d[j];
    }

    // Walk the matrices from the output back to the input.
    for (int l = weights.length - 1; l >= 0; l--) {
      int nIn = layerSizes[l];
      int nOut = layerSizes[l + 1];

      // dEdy[l] is rebuilt with += below, so clear it first.
      for (int i = 0; i < nIn; i++) {
        dEdy[l][i] = 0;
      }

      for (int j = 0; j < nOut; j++) {
        // g = dE/dxi_j = dE/dy_j * sigma'(xi_j).
        double g;
        if (classifier && l == weights.length - 1) {
          g = dEdy[l + 1][j];                                    // softmax + cross-entropy
        } else if (classifier) {
          g = dEdy[l + 1][j] * (outputs[l + 1][j] > 0 ? 1 : 0);  // ReLU: sigma' = 1 if xi > 0, else 0
        } else {
          g = dEdy[l + 1][j] * outputs[l + 1][j] * (1 - outputs[l + 1][j]);  // sigmoid: sigma' = y(1 - y)
        }

        // The bias behaves like a weight whose input is always 1.
        gradients[l][j * (nIn + 1)] += g;

        for (int i = 0; i < nIn; i++) {
          gradients[l][j * (nIn + 1) + (i + 1)] += g * outputs[l][i];   // dE/dw_ji = g * y_i
          dEdy[l][i] += g * weights[l][j * (nIn + 1) + (i + 1)];        // dE/dy_i = sum_j g * w_ji
        }
      }
    }
  }

  /**
   * Error of one example. Runs {@link #forward}, so it overwrites {@code outputs}
   * but leaves the weights and the gradients untouched.
   *
   * @param x input vector
   * @param d desired output
   * @return cross-entropy -sum_i d_i log y_i in classifier mode (slide 99, without the 1/p),
   *         otherwise the squared error 1/2 sum_j (y_j - d_j)^2
   */
  public double error(double[] x, double[] d) {
    double[] y = forward(x);

    if (classifier) {
      double ce = 0;
      for (int i = 0; i < y.length; i++) {
        ce -= d[i] * Math.log(y[i]);
      }
      return ce;
    }

    double sum = 0;
    for (int j = 0; j < y.length; j++) {
      double diff = y[j] - d[j];
      sum += diff * diff;
    }
    return sum / 2;
  }

  /**
   * Plain gradient descent step, w = w - eps * dE/dw. Same as {@code update(eps, 0)}.
   *
   * @param eps learning rate
   */
  public void update(double eps) {
    update(eps, 0);
  }

  /**
   * Gradient descent step with momentum (slide 122):
   * dw(t) = -eps * dE/dw + alpha * dw(t-1), then w(t+1) = w(t) + dw(t).
   * Consumes the accumulated gradients and resets them to 0 for the next minibatch.
   *
   * @param eps   learning rate
   * @param alpha momentum, 0 &lt;= alpha &lt; 1 (0 gives plain gradient descent)
   */
  public void update(double eps, double alpha) {
    for (int l = 0; l < weights.length; l++) {
      for (int k = 0; k < weights[l].length; k++) {
        double dw = -eps * gradients[l][k] + alpha * deltaW[l][k];
        weights[l][k] += dw;
        deltaW[l][k] = dw;
        gradients[l][k] = 0;
      }
    }
  }
}
