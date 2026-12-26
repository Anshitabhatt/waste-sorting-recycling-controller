package pbl.foundations;

import java.util.Arrays;

public class LearningRulesDemo {

    // 1. Hebbian learning: neurons that activate together strengthen connection
    static void hebbianDemo() {
        double[] x = {1, 1};
        double y = 1;
        double lr = 0.1;

        double[] w = {0, 0};

        for (int i = 0; i < w.length; i++)
            w[i] += lr * x[i] * y;

        System.out.println("1. Hebbian Learning");
        System.out.println("Updated weights: " + Arrays.toString(w));
    }

    // 2. Modified Hebbian: include weight decay to prevent unlimited growth
    static void modifiedHebbianDemo() {
        double[] x = {1, 1};
        double y = 1;
        double lr = 0.1;
        double decay = 0.05;

        double[] w = {0.5, 0.5};

        for (int i = 0; i < w.length; i++)
            w[i] += lr * (x[i] * y - decay * w[i]);

        System.out.println("\n2. Modified Hebbian Learning");
        System.out.println("Updated weights: " + Arrays.toString(w));
    }

    // 3. Competitive learning: closest prototype wins and moves toward input
    static void competitiveDemo() {
        double[] x = {0.8, 0.2};

        double[][] prototypes = {
            {0.1, 0.9},
            {0.7, 0.3}
        };

        int winner = -1;
        double bestDistance = Double.MAX_VALUE;

        for (int j = 0; j < prototypes.length; j++) {
            double distance = 0;

            for (int i = 0; i < x.length; i++) {
                double d = x[i] - prototypes[j][i];
                distance += d * d;
            }

            if (distance < bestDistance) {
                bestDistance = distance;
                winner = j;
            }
        }

        double lr = 0.2;

        for (int i = 0; i < x.length; i++)
            prototypes[winner][i] +=
                lr * (x[i] - prototypes[winner][i]);

        System.out.println("\n3. Competitive Learning");
        System.out.println("Winning neuron: " + winner);
        System.out.println(
            "Updated prototype: " +
            Arrays.toString(prototypes[winner])
        );
    }

    // 4. Error-correction learning:
    // weight update depends on target - prediction
    static void errorCorrectionDemo() {
        double x = 1.0;
        double target = 1.0;
        double prediction = 0.4;
        double w = 0.2;
        double lr = 0.1;

        double error = target - prediction;
        w += lr * error * x;

        System.out.println("\n4. Error-Correction Learning");
        System.out.printf("Error: %.3f%n", error);
        System.out.printf("Updated weight: %.3f%n", w);
    }

    // 5. Tiny energy-based / Boltzmann-style demonstration
    static void energyDemo() {
        int s1 = 1;
        int s2 = -1;

        double w12 = 0.8;
        double b1 = 0.2;
        double b2 = -0.1;

        // Energy of a simple two-unit state
        double energy =
            -(w12 * s1 * s2)
            - (b1 * s1)
            - (b2 * s2);

        double probabilityWeight = Math.exp(-energy);

        System.out.println("\n5. Energy-Based / Boltzmann Concept");
        System.out.printf("State: [%d, %d]%n", s1, s2);
        System.out.printf("Energy: %.3f%n", energy);
        System.out.printf(
            "Unnormalised probability exp(-E): %.3f%n",
            probabilityWeight
        );

        System.out.println(
            "Lower-energy states receive higher probability."
        );
    }

    public static void main(String[] args) {

        System.out.println("LEARNING RULES DEMONSTRATION");
        System.out.println("============================");

        hebbianDemo();
        modifiedHebbianDemo();
        competitiveDemo();
        errorCorrectionDemo();
        energyDemo();

        System.out.println("\nAll learning-rule demos completed.");
    }
}
