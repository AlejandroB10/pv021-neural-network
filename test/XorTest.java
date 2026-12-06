import java.util.Random;

/**
 * Trains a small sigmoid network on XOR with online gradient descent
 * and checks that all four examples are classified correctly.
 */
public class XorTest {
  public static void main(String[] args) {

    // The four training examples (x_k, d_k).
    double[][] X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double[][] D = {{0}, {1}, {1}, {0}};

    // Two hidden neurons are enough for XOR in theory, but with 2 or 3 the
    // training gets stuck for seed 2 (local minimum or flat region, slides 113 and 116).
    // Four hidden neurons learn XOR for every allowed seed (0, 1, 2, 3, 42); this test runs 42.
    Network net = new Network(2, 4, 1);

    // Random initial weights in [-1, 1).
    Random rnd = new Random(42);
    for (int l = 0; l < net.weights.length; l++) {
      double[] w = new double[net.gradients[l].length];
      for (int k = 0; k < w.length; k++) {
        w[k] = rnd.nextDouble() * 2 - 1;   // [0, 1) -> [-1, 1)
      }
      net.setWeights(l, w);
    }

    // Online learning: one update after every example.
    int epochs = 10000;
    double eps = 0.5;
    for (int epoch = 0; epoch < epochs; epoch++) {
      for (int k = 0; k < X.length; k++) {
        net.forward(X[k]);
        net.backward(D[k]);
        net.update(eps);
      }
    }

    // Each output must be on the right side of 0.5: above for d = 1, below for d = 0.
    for (int k = 0; k < X.length; k++) {
      double[] y = net.forward(X[k]);
      boolean ok = (D[k][0] == 1) ? y[0] > 0.5 : y[0] < 0.5;
      Check.isTrue("xor " + k, ok);
    }

    Check.finish();
  }
}
