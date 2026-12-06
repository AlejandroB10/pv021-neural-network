import java.util.Random;

// XOR: the first real training. The network must learn the 4 examples
// by repeating forward -> backward -> update many times.
public class XorTest {
  public static void main(String[] args) {

    // STEP 1. The 4 training examples (x_k, d_k).
    double[][] X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double[][] D = {{0}, {1}, {1}, {0}};

    // STEP 2. Create the network: 2 inputs, one hidden layer, 1 output.
    // 4 hidden neurons: 2 is the theoretical minimum for XOR, but with 2 (and 3)
    // seed 2 gets stuck (local minimum / flat region, slides 113 and 116).
    Network net = new Network(2, 4, 1);

    // STEP 3. Random initial weights w(0) in [-1, 1), same pattern as GradientCheckTest.
    //   Allowed seeds: 0, 1, 2, 3, 42.
    Random rnd = new Random(42);
    for (int l = 0; l < net.weights.length; l++) {
      double[] w = new double[net.gradients[l].length];
      for (int k = 0; k < w.length; k++) {
        w[k] = rnd.nextDouble() * 2 - 1;   // [0, 1) -> [-1, 1)
      }
      net.setWeights(l, w);
    }

    // STEP 4. Training loop: repeat for many epochs; in every epoch go over
    //   the 4 examples k and do forward(x_k), backward(d_k), update(eps).
    int epochs = 10000;
    double eps = 0.5;
    for (int epoch = 0; epoch < epochs; epoch++) {
      for (int k = 0; k < X.length; k++) {
        net.forward(X[k]);
        net.backward(D[k]);
        net.update(eps);
      } // end of the loop over examples k
    } // end of the loop over epochs

    // STEP 5. After training: for every example, the output must be on the
    //   right side of 0.5 (above for d = 1, below for d = 0).
    //   Check.isTrue(name, condition) is available.
    for (int k = 0; k < X.length; k++) {
      double[] y = net.forward(X[k]);
      boolean ok = (D[k][0] == 1) ? y[0] > 0.5 : y[0] < 0.5;
      Check.isTrue("xor " + k, ok);
    }

    Check.finish();
  }
}
