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
    // STEP 2. Fill every weight matrix l with random values in [-1, 1).
    //   A matrix has the same size as gradients[l] (created by the constructor),
    //   so use new double[net.gradients[l].length], fill it, then setWeights(l, ...).
    Random rnd = new Random(42);
    for (int l = 0; l < net.weights.length; l++) {
      double[] w = new double[net.gradients[l].length];
      for (int k = 0; k < w.length; k++) {
        w[k] = rnd.nextDouble() * 2 - 1;   // [0, 1) -> [-1, 1)
      }
      net.setWeights(l, w);
    }

    // STEP 4. forward(x) then backward(d): gradients now holds backprop's answer.
    net.forward(x);
    net.backward(d);

    // STEP 5. For every matrix l and every cell k:
    //   save the weight, set it to w + h -> E+, set it to w - h -> E-, restore it,
    //   numeric = (E+ - E-) / (2h), and compare it with gradients[l][k].
    //   error() runs forward, which overwrites outputs but never gradients,
    //   so backprop's answer stays intact during the whole loop.
    double h = 1e-5;
    for (int l = 0; l < net.weights.length; l++) {
      for (int k = 0; k < net.weights[l].length; k++) {
        double old = net.weights[l][k];

        net.weights[l][k] = old + h;          // A: E(w + h)
        double ePlus = net.error(x, d);

        net.weights[l][k] = old - h;          // B: E(w - h)
        double eMinus = net.error(x, d);

        net.weights[l][k] = old;              // C: restore, the next weight needs the original net

        double numeric = (ePlus - eMinus) / (2 * h);   // D: central difference
        Check.close(name + " l=" + l + " k=" + k, numeric, net.gradients[l][k], 1e-6);
      }
    }
  }
}
