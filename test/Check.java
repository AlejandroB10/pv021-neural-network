/**
 * Minimal assertion helpers for the plain-javac test runner ({@code ./test.sh}).
 *
 * <p>A test is a class named {@code *Test} with a {@code main} method that calls
 * these checks and ends with {@link #finish()}. Every check prints one line,
 * so a failing run shows all mismatches at once instead of stopping at the first.
 */
public final class Check {

    private static int failures = 0;

    private Check() {
    }

    /** Passes when |expected - actual| <= tolerance. NaN always fails. */
    public static void close(String name, double expected, double actual, double tolerance) {
        boolean ok = Math.abs(expected - actual) <= tolerance;
        report(ok, String.format("%-28s expected %12.6f  got %12.6f", name, expected, actual));
    }

    /** Passes when the condition holds. */
    public static void isTrue(String name, boolean condition) {
        report(condition, name);
    }

    /** Call last in a test's main: exits with status 1 if any check failed. */
    public static void finish() {
        if (failures > 0) {
            System.out.println(failures + " check(s) FAILED");
            System.exit(1);
        }
        System.out.println("all checks passed");
    }

    private static void report(boolean ok, String line) {
        System.out.println((ok ? "  PASS  " : "  FAIL  ") + line);
        if (!ok) {
            failures++;
        }
    }
}
