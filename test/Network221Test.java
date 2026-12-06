/**
 * Checks forward, backward and one update against the worked 2-2-1 example
 * of the lecture notes (note 14): x = (0.5, 1), d = 0, eps = 1.
 * Expected values are rounded to four decimals, as in the notes.
 */
public class Network221Test {
  public static void main(String[] args) {
    Network net = new Network(2, 2, 1);
    net.setWeights(0, new double[]{-1, 1, 0.5, 0.5, -1, 1});
    net.setWeights(1, new double[]{-0.5, 1, 2});

    double[] out = net.forward(new double[]{0.5, 1});
    Check.close("y3", 0.5, net.outputs[1][0], 1e-4);
    Check.close("y4", 0.7311, net.outputs[1][1], 1e-4);
    Check.close("y5", 0.8119, out[0], 1e-4);

    net.backward(new double[]{0});
    Check.close("dE/dw53", 0.0620, net.gradients[1][1], 1e-4);
    Check.close("dE/dw31", 0.0155, net.gradients[0][1], 1e-4);
    Check.close("dE/dw42", 0.0488, net.gradients[0][5], 1e-4);

    net.update(1.0);
    Check.close("w53", 0.9380, net.weights[1][1], 1e-4);
    out = net.forward(new double[]{0.5, 1});
    Check.close("y5 after", 0.7654, out[0], 1e-4);
    Check.close("E after", 0.2929, net.error(new double[]{0.5, 1}, new double[]{0}), 1e-4);

    Check.finish();
  }
}
