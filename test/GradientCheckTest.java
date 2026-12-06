import java.util.Random;

// Numerical gradient check: compares backward's dE/dw with the definition
//   dE/dw ~ ( E(w + h) - E(w - h) ) / (2h)
// for EVERY weight, on two networks with random weights (seed 42):
//   - 3-4-2 logistic + squared error  (the original network)
//   - 3-4-3 ReLU hidden + softmax + cross-entropy (classifier)
public class GradientCheckTest {
  public static void main(String[] args) {
    check("sigmoid", new Network(3, 4, 2), new double[]{0.2, -0.5, 0.9}, new double[]{1, 0});
    check("softmax", new Network(true, 3, 4, 3), new double[]{0.2, -0.5, 0.9}, new double[]{0, 1, 0});
    Check.finish();
  }

  static void check(String name, Network net, double[] x, double[] d) {
    // Random weights in [-1, 1); each matrix has the same size as gradients[l].
    Random rnd = new Random(42);
    for (int l = 0; l < net.weights.length; l++) {
      double[] w = new double[net.gradients[l].length];
      for (int k = 0; k < w.length; k++) {
        w[k] = rnd.nextDouble() * 2 - 1;   // [0, 1) -> [-1, 1)
      }
      net.setWeights(l, w);
    }

    // Backprop's answer, kept in gradients during the whole loop below.
    net.forward(x);
    net.backward(d);

    // Central difference for every weight. error() runs forward, which overwrites
    // outputs but never gradients, so backprop's answer is not disturbed.
    double h = 1e-5;
    for (int l = 0; l < net.weights.length; l++) {
      for (int k = 0; k < net.weights[l].length; k++) {
        double old = net.weights[l][k];

        net.weights[l][k] = old + h;          // E(w + h)
        double ePlus = net.error(x, d);

        net.weights[l][k] = old - h;          // E(w - h)
        double eMinus = net.error(x, d);

        net.weights[l][k] = old;              // restore before checking the next weight

        double numeric = (ePlus - eMinus) / (2 * h);
        Check.close(name + " l=" + l + " k=" + k, numeric, net.gradients[l][k], 1e-6);
      }
    }
  }
}
