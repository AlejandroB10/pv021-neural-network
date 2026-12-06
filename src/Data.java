import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads the dataset CSV files.
 * <ul>
 *   <li>{@code *_vectors.csv}: one image per line, pixel values 0..255 separated by commas.</li>
 *   <li>{@code *_labels.csv}: one class per line, matching the image on the same line.</li>
 * </ul>
 *
 * @author Alejandro Rafael Bordón Duarte (UČO 596461)
 * @author Héctor Balbastre Aparisi (UČO 596434)
 */
public class Data {

  private Data() {}   // static methods only

  /**
   * Reads a vectors file and scales every pixel to [0, 1] by dividing by 255.
   *
   * @param path CSV file with one image per line
   * @return one row per line, in file order
   * @throws IOException if the file cannot be read
   */
  public static double[][] readVectors(String path) throws IOException {
    List<double[]> rows = new ArrayList<>();
    try (BufferedReader in = new BufferedReader(new FileReader(path), 1 << 20)) {
      String line;
      while ((line = in.readLine()) != null) {
        if (line.isEmpty()) continue;
        rows.add(parseRow(line));
      }
    }
    return rows.toArray(new double[0][]);
  }

  /**
   * Reads a labels file with one integer per line.
   *
   * @param path CSV file with one label per line
   * @return the labels in file order
   * @throws IOException if the file cannot be read
   */
  public static int[] readLabels(String path) throws IOException {
    List<Integer> labels = new ArrayList<>();
    try (BufferedReader in = new BufferedReader(new FileReader(path))) {
      String line;
      while ((line = in.readLine()) != null) {
        line = line.trim();
        if (line.isEmpty()) continue;
        labels.add(Integer.parseInt(line));
      }
    }
    int[] out = new int[labels.size()];
    for (int i = 0; i < out.length; i++) out[i] = labels.get(i);
    return out;
  }

  // Parses "0,0,4,255,..." without String.split, which is much slower on 60 000 lines.
  // Each integer is built digit by digit while walking the characters.
  private static double[] parseRow(String line) {
    int count = 1;
    for (int i = 0; i < line.length(); i++) if (line.charAt(i) == ',') count++;
    double[] row = new double[count];
    int value = 0, k = 0;
    for (int i = 0; i < line.length(); i++) {
      char c = line.charAt(i);
      if (c == ',') {
        row[k++] = value / 255.0;
        value = 0;
      } else if (c >= '0' && c <= '9') {
        value = value * 10 + (c - '0');
      }
    }
    row[k] = value / 255.0;
    return row;
  }
}
