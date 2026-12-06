// Softmax output layer (slide 99): y_i = e^(xi_i) / sum_{j in Y} e^(xi_j).
// A 2-3 network with only biases, so xi = (2, 1, 0) whatever the input.
public class SoftmaxTest {
  public static void main(String[] args) {
    Network net = new Network(true, 2, 3);
    net.setWeights(0, new double[]{2, 0, 0,   1, 0, 0,   0, 0, 0});
    double[] y = net.forward(new double[]{0.5, 1});

    // e^2 = 7.389, e^1 = 2.718, e^0 = 1, sum = 11.107
    Check.close("y_0", 0.6652, y[0], 1e-4);
    Check.close("y_1", 0.2447, y[1], 1e-4);
    Check.close("y_2", 0.0900, y[2], 1e-4);
    Check.close("sum = 1", 1.0, y[0] + y[1] + y[2], 1e-12);

    // ReLU hidden layer: a 2-2-2 classifier whose hidden biases give xi = (-1, 1.5).
    Network deep = new Network(true, 2, 2, 2);
    deep.setWeights(0, new double[]{-1, 0, 0,   1.5, 0, 0});
    deep.setWeights(1, new double[]{0, 0, 0,   0, 0, 0});
    double[] z = deep.forward(new double[]{0.5, 1});
    Check.close("ReLU(-1) = 0", 0.0, deep.outputs[1][0], 1e-12);
    Check.close("ReLU(1.5) = 1.5", 1.5, deep.outputs[1][1], 1e-12);
    Check.close("equal xi -> 0.5", 0.5, z[0], 1e-12);

    Check.finish();
  }
}
