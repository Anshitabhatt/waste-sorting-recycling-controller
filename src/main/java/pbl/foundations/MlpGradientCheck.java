package pbl.foundations;

import java.util.Random;

public class MlpGradientCheck {

    static final double[][] X = {
        {0,0},
        {0,1},
        {1,0},
        {1,1}
    };

    static final double[] Y = {0,1,1,0};

    static final int H = 4;

    // 8 input weights + 4 hidden biases
    // + 4 output weights + 1 output bias = 17
    public static final int N =
            H * 2 + H + H + 1;

    public static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    static double loss(double[] parameters) {

        double totalLoss = 0;

        for (int i = 0; i < X.length; i++) {

            double[] hidden = new double[H];

            double outputInput =
                    parameters[3 * H + H];

            for (int j = 0; j < H; j++) {

                double hiddenInput =
                        parameters[j * 2] * X[i][0]
                      + parameters[j * 2 + 1] * X[i][1]
                      + parameters[2 * H + j];

                hidden[j] = sigmoid(hiddenInput);

                outputInput +=
                        parameters[3 * H + j]
                        * hidden[j];
            }

            double prediction = sigmoid(outputInput);

            totalLoss += -(
                Y[i] * Math.log(prediction + 1e-12)
                + (1 - Y[i])
                * Math.log(1 - prediction + 1e-12)
            );
        }

        return totalLoss / X.length;
    }

    static double[] backprop(double[] parameters) {

        double[] gradient = new double[N];

        for (int i = 0; i < X.length; i++) {

            double[] hidden = new double[H];

            double outputInput =
                    parameters[3 * H + H];

            for (int j = 0; j < H; j++) {

                double hiddenInput =
                        parameters[j * 2] * X[i][0]
                      + parameters[j * 2 + 1] * X[i][1]
                      + parameters[2 * H + j];

                hidden[j] = sigmoid(hiddenInput);

                outputInput +=
                        parameters[3 * H + j]
                        * hidden[j];
            }

            double prediction = sigmoid(outputInput);

            double outputGradient =
                    (prediction - Y[i]) / X.length;

            // Output bias
            gradient[3 * H + H] += outputGradient;

            for (int j = 0; j < H; j++) {

                // Hidden -> output weight
                gradient[3 * H + j] +=
                        outputGradient * hidden[j];

                // Chain rule through hidden sigmoid
                double hiddenGradient =
                        outputGradient
                      * parameters[3 * H + j]
                      * hidden[j]
                      * (1 - hidden[j]);

                // Input -> hidden weights
                gradient[j * 2] +=
                        hiddenGradient * X[i][0];

                gradient[j * 2 + 1] +=
                        hiddenGradient * X[i][1];

                // Hidden bias
                gradient[2 * H + j] +=
                        hiddenGradient;
            }
        }

        return gradient;
    }

    public static double maxRelativeError(
            double[] parameters) {

        double[] analytical =
                backprop(parameters);

        double epsilon = 1e-5;
        double maxError = 0;

        for (int i = 0; i < N; i++) {

            double original = parameters[i];

            parameters[i] = original + epsilon;
            double lossPlus = loss(parameters);

            parameters[i] = original - epsilon;
            double lossMinus = loss(parameters);

            parameters[i] = original;

            double numerical =
                    (lossPlus - lossMinus)
                    / (2 * epsilon);

            double relativeError =
                    Math.abs(
                        analytical[i] - numerical
                    )
                    /
                    Math.max(
                        1e-12,
                        Math.abs(analytical[i])
                        + Math.abs(numerical)
                    );

            maxError =
                    Math.max(maxError, relativeError);
        }

        return maxError;
    }

    public static void main(String[] args) {

        Random random = new Random(42);

        double[] parameters =
                new double[N];

        for (int i = 0; i < N; i++) {
            parameters[i] =
                    random.nextGaussian();
        }

        double maxError =
                maxRelativeError(parameters);

        System.out.println(
            "FULL-NETWORK GRADIENT CHECK"
        );

        System.out.println(
            "Network: 2 inputs -> 4 hidden -> 1 output"
        );

        System.out.println(
            "Parameters checked: " + N
        );

        System.out.printf(
            "Maximum relative error: %.2e%n",
            maxError
        );

        if (maxError < 1e-6) {
            System.out.println(
                "FULL GRADIENT CHECK PASSED"
            );
        } else {
            System.out.println(
                "FULL GRADIENT CHECK FAILED"
            );
        }
    }
}
