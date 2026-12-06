import java.util.Random;

// Minibatch accumulation (slide 97): backward on every k in T adds up
//   sum_{k in T} dE_k/dw  in gradients, and update consumes it and resets it to 0.
public class MinibatchTest {
  public static void main(String[] args) {
    Network net = new Network(true, 3, 4, 3);
    net.initHe(new Random(42));
    double[] x1 = {0.2, -0.5, 0.9}, d1 = {0, 1, 0};
    double[] x2 = {0.7, 0.1, -0.3}, d2 = {1, 0, 0};

    // Gradient of each example alone. update(0.0) resets gradients without moving weights.
    double[][] g1 = gradientOf(net, x1, d1);
    double[][] g2 = gradientOf(net, x2, d2);

    // Both examples in one minibatch: two backward calls, no update in between.
    net.forward(x1); net.backward(d1);
    net.forward(x2); net.backward(d2);
    double worst = 0;
    for (int l = 0; l < net.gradients.length; l++)
      for (int k = 0; k < net.gradients[l].length; k++)
        worst = Math.max(worst, Math.abs(net.gradients[l][k] - (g1[l][k] + g2[l][k])));
    Check.close("minibatch gradient = g1 + g2 (max difference)", 0.0, worst, 1e-12);

    // update consumes the sum and leaves gradients at 0.
    net.update(0.1);
    boolean allZero = true;
    for (double[] row : net.gradients) for (double v : row) if (v != 0) allZero = false;
    Check.isTrue("update resets gradients to 0", allZero);

    Check.finish();
  }

  static double[][] gradientOf(Network net, double[] x, double[] d) {
    net.forward(x);
    net.backward(d);
    double[][] copy = new double[net.gradients.length][];
    for (int l = 0; l < copy.length; l++) copy[l] = net.gradients[l].clone();
    net.update(0.0);
    return copy;
  }
}
