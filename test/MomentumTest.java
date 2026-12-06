// Momentum (slide 122): dw(t) = -eps * sum_{k in T} grad E_k + alpha * dw(t-1),  w(t+1) = w(t) + dw(t),
// with dw(-1) = 0 (note 20). Uses the 2-2-1 network of note 14 (x = (0.5, 1), d = 0).
public class MomentumTest {
  public static void main(String[] args) {
    double eps = 1.0, alpha = 0.5;
    double[] x = {0.5, 1}, d = {0};
    Network net = new Network(2, 2, 1);
    net.setWeights(0, new double[]{-1, 1, 0.5, 0.5, -1, 1});
    net.setWeights(1, new double[]{-0.5, 1, 2});

    // Step 0: dw(-1) = 0, so the first step is plain SGD (same as Network221Test).
    net.forward(x); net.backward(d);
    double g0 = net.gradients[1][1];                 // dE/dw53 at w(0)
    net.update(eps, alpha);
    double w53_1 = net.weights[1][1];
    Check.close("step 0: w53 = 1 - eps*g0 (plain SGD)", 0.9380, w53_1, 1e-4);

    // Step 1: dw(1) = -eps*g1 + alpha*dw(0), with dw(0) = -eps*g0.
    net.forward(x); net.backward(d);
    double g1 = net.gradients[1][1];                 // dE/dw53 at w(1)
    net.update(eps, alpha);
    double expected = w53_1 + (-eps * g1 + alpha * (-eps * g0));
    Check.close("step 1: w53 includes alpha * previous step", expected, net.weights[1][1], 1e-12);

    // Without momentum the second step would be smaller: the alpha term really acts.
    Check.isTrue("momentum term changes the step", Math.abs(alpha * eps * g0) > 1e-6);

    // update consumes the gradient as before.
    boolean allZero = true;
    for (double[] row : net.gradients) for (double v : row) if (v != 0) allZero = false;
    Check.isTrue("gradients reset to 0 after update", allZero);

    Check.finish();
  }
}
