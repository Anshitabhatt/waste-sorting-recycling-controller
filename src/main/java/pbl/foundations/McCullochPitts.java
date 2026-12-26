package pbl.foundations;

/**
 * McCulloch-Pitts neuron:
 * binary inputs, fixed weights and a hard threshold.
 */
public class McCullochPitts {

    static int fire(int[] x, int[] w, int theta) {
        int sum = 0;

        for (int i = 0; i < x.length; i++) {
            sum += w[i] * x[i];
        }

        return sum >= theta ? 1 : 0;
    }

    public static void main(String[] args) {

        int[][] inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };

        System.out.println("===== McCULLOCH-PITTS NEURON =====");

        System.out.println("\nAND:");
        for (int[] x : inputs) {
            System.out.printf(
                "%d AND %d -> %d%n",
                x[0], x[1],
                fire(x, new int[]{1, 1}, 2)
            );
        }

        System.out.println("\nOR:");
        for (int[] x : inputs) {
            System.out.printf(
                "%d OR %d -> %d%n",
                x[0], x[1],
                fire(x, new int[]{1, 1}, 1)
            );
        }

        System.out.println("\nNAND:");
        for (int[] x : inputs) {
            System.out.printf(
                "%d NAND %d -> %d%n",
                x[0], x[1],
                fire(x, new int[]{-1, -1}, -1)
            );
        }

        System.out.println("\nNOT:");
        System.out.println(
            "NOT 0 -> " +
            fire(new int[]{0}, new int[]{-1}, 0)
        );

        System.out.println(
            "NOT 1 -> " +
            fire(new int[]{1}, new int[]{-1}, 0)
        );

        // Check whether any single threshold neuron can solve XOR.
        int[] xor = {0, 1, 1, 0};

        int tried = 0;
        int found = 0;

        for (int w1 = -3; w1 <= 3; w1++) {
            for (int w2 = -3; w2 <= 3; w2++) {
                for (int theta = -6; theta <= 6; theta++) {

                    tried++;
                    boolean correct = true;

                    for (int i = 0; i < inputs.length; i++) {

                        int prediction = fire(
                            inputs[i],
                            new int[]{w1, w2},
                            theta
                        );

                        if (prediction != xor[i]) {
                            correct = false;
                            break;
                        }
                    }

                    if (correct) {
                        found++;
                    }
                }
            }
        }

        System.out.println(
            "\nXOR search: " + tried +
            " settings tried, " + found +
            " compute XOR."
        );

        System.out.println(
            "A single threshold neuron cannot solve XOR."
        );
    }
}
