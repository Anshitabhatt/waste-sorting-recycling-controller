package pbl.foundations;

public class NeuronXor {

    static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    public static void main(String[] args) {

        double[][] x = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };

        // XOR gate targets
        double[] y = {0, 1, 1, 0};

        double w1 = 0.1;
        double w2 = -0.1;
        double bias = 0.0;

        double learningRate = 0.5;

        for (int epoch = 0; epoch <= 2000; epoch++) {

            double loss = 0;

            for (int i = 0; i < x.length; i++) {

                double z =
                    w1 * x[i][0] +
                    w2 * x[i][1] +
                    bias;

                double prediction = sigmoid(z);

                double error = prediction - y[i];

                loss += -(
                    y[i] * Math.log(prediction)
                    + (1 - y[i])
                    * Math.log(1 - prediction)
                );

                w1 -= learningRate * error * x[i][0];
                w2 -= learningRate * error * x[i][1];
                bias -= learningRate * error;
            }

            if (epoch % 500 == 0) {
                System.out.printf(
                    "epoch %d  loss %.4f%n",
                    epoch,
                    loss / 4
                );
            }
        }

        System.out.println("\nFinal XOR predictions:");

        for (int i = 0; i < x.length; i++) {

            double prediction = sigmoid(
                w1 * x[i][0]
                + w2 * x[i][1]
                + bias
            );

            System.out.printf(
                "%d XOR %d -> %.3f%n",
                (int) x[i][0],
                (int) x[i][1],
                prediction
            );
        }

        System.out.println(
            "\nA single sigmoid neuron fails because XOR is not linearly separable."
        );
    }
}
