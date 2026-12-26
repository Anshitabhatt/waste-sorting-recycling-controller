package pbl.foundations;

import java.util.Random;

public class MlpXor {

    static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    public static void main(String[] args) {

        double[][] x = {{0,0}, {0,1}, {1,0}, {1,1}};
        double[] y = {0, 1, 1, 0};

        Random random = new Random(42);

        int hiddenSize = 4;

        double[][] w1 = new double[hiddenSize][2];
        double[] b1 = new double[hiddenSize];

        double[] w2 = new double[hiddenSize];
        double b2 = 0;

        for (int j = 0; j < hiddenSize; j++) {
            w1[j][0] = random.nextGaussian();
            w1[j][1] = random.nextGaussian();
            w2[j] = random.nextGaussian();
        }

        double learningRate = 0.5;

        for (int epoch = 0; epoch <= 10000; epoch++) {

            double loss = 0;

            for (int i = 0; i < x.length; i++) {

                // ---------- Forward pass ----------
                double[] hidden = new double[hiddenSize];
                double outputInput = b2;

                for (int j = 0; j < hiddenSize; j++) {

                    double hiddenInput =
                            w1[j][0] * x[i][0]
                          + w1[j][1] * x[i][1]
                          + b1[j];

                    hidden[j] = sigmoid(hiddenInput);

                    outputInput += w2[j] * hidden[j];
                }

                double prediction = sigmoid(outputInput);

                loss += -(
                    y[i] * Math.log(prediction)
                    + (1 - y[i]) * Math.log(1 - prediction)
                );

                // ---------- Backpropagation ----------
                // For sigmoid + binary cross-entropy:
                // dL/dz = prediction - target
                double outputGradient = prediction - y[i];

                for (int j = 0; j < hiddenSize; j++) {

                    double hiddenGradient =
                            outputGradient
                          * w2[j]
                          * hidden[j]
                          * (1 - hidden[j]);

                    w2[j] -= learningRate
                           * outputGradient
                           * hidden[j];

                    w1[j][0] -= learningRate
                              * hiddenGradient
                              * x[i][0];

                    w1[j][1] -= learningRate
                              * hiddenGradient
                              * x[i][1];

                    b1[j] -= learningRate * hiddenGradient;
                }

                b2 -= learningRate * outputGradient;
            }

            if (epoch % 2000 == 0) {
                System.out.printf(
                    "epoch %d  loss %.4f%n",
                    epoch,
                    loss / 4
                );
            }
        }

        System.out.println("\nFinal XOR predictions:");

        for (int i = 0; i < x.length; i++) {

            double outputInput = b2;

            for (int j = 0; j < hiddenSize; j++) {

                double hidden = sigmoid(
                    w1[j][0] * x[i][0]
                    + w1[j][1] * x[i][1]
                    + b1[j]
                );

                outputInput += w2[j] * hidden;
            }

            System.out.printf(
                "%d XOR %d -> %.3f%n",
                (int) x[i][0],
                (int) x[i][1],
                sigmoid(outputInput)
            );
        }
    }
}
