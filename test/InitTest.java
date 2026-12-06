import java.util.Random;

// He initialisation (slide 140): weights w ~ N(0, 2/n), n = inputs of the neuron;
// biases start at 0 (note 21: 0 is fine for biases, never for weights).
public class InitTest {
  public static void main(String[] args) {
    Network net = new Network(true, 784, 128, 10);
    net.initHe(new Random(42));

    for (int l = 0; l < net.weights.length; l++) {
      int nIn = net.layerSizes[l];
      int nOut = net.layerSizes[l + 1];
      double[] w = net.weights[l];
      Check.isTrue("matrix " + l + " has the right size", w.length == nOut * (nIn + 1));

      boolean biasesZero = true;
      double sum = 0, sumSq = 0;
      int count = 0;
      for (int j = 0; j < nOut; j++) {
        if (w[j * (nIn + 1)] != 0) biasesZero = false;            // column 0 = bias
        for (int i = 0; i < nIn; i++) {
          double v = w[j * (nIn + 1) + (i + 1)];
          sum += v; sumSq += v * v; count++;
        }
      }
      double mean = sum / count;
      double std = Math.sqrt(sumSq / count - mean * mean);
      double expected = Math.sqrt(2.0 / nIn);
      Check.isTrue("matrix " + l + " biases are 0", biasesZero);
      Check.close("matrix " + l + " mean ~ 0", 0.0, mean, 0.05 * expected);
      Check.close("matrix " + l + " std ~ sqrt(2/" + nIn + ")", expected, std, 0.05 * expected);
    }

    Check.finish();
  }
}
