package pbl.sequence;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public final class WasteStreamDataset {

    public static final int SEQUENCE_LENGTH = 5;
    public static final int FEATURES = 6;

    public static final class Sample {

        public final float[][] sequence;
        public final float targetPurity;

        Sample(
                float[][] sequence,
                float targetPurity) {

            this.sequence = sequence;
            this.targetPurity = targetPurity;
        }
    }


    private WasteStreamDataset() {
    }


    /*
     * TACO is a static image dataset and does not
     * contain real conveyor timestamps.
     *
     * Therefore this temporal component uses a
     * deterministic simulated recycling stream.
     *
     * Features at each time step:
     *
     * 0 plastic proportion
     * 1 metal proportion
     * 2 glass proportion
     * 3 paper/cardboard proportion
     * 4 non-target proportion
     * 5 purity
     */
    public static List<Sample> generate(
            int sampleCount,
            long seed) {

        Random random =
            new Random(seed);

        List<Sample> samples =
            new ArrayList<>();


        for (int sample = 0;
             sample < sampleCount;
             sample++) {

            int dominantClass =
                random.nextInt(5);

            float[][] fullSequence =
                new float[
                    SEQUENCE_LENGTH + 1
                ][FEATURES];


            double purity =
                0.60
                + random.nextDouble()
                * 0.35;


            for (int t = 0;
                 t <= SEQUENCE_LENGTH;
                 t++) {

                /*
                 * Smooth temporal change.
                 */
                purity +=
                    random.nextGaussian()
                    * 0.035;

                purity =
                    Math.max(
                        0.45,
                        Math.min(
                            0.99,
                            purity
                        )
                    );


                double[] composition =
                    new double[5];


                composition[
                    dominantClass
                ] = purity;


                double remaining =
                    1.0 - purity;

                double randomTotal = 0.0;


                for (int c = 0;
                     c < 5;
                     c++) {

                    if (c ==
                            dominantClass) {

                        continue;
                    }

                    composition[c] =
                        0.1
                        + random.nextDouble();

                    randomTotal +=
                        composition[c];
                }


                for (int c = 0;
                     c < 5;
                     c++) {

                    if (c ==
                            dominantClass) {

                        continue;
                    }

                    composition[c] =
                        remaining
                        * composition[c]
                        / randomTotal;
                }


                for (int c = 0;
                     c < 5;
                     c++) {

                    fullSequence[t][c] =
                        (float)
                            composition[c];
                }


                fullSequence[t][5] =
                    (float) purity;
            }


            float[][] input =
                new float[
                    SEQUENCE_LENGTH
                ][FEATURES];


            for (int t = 0;
                 t < SEQUENCE_LENGTH;
                 t++) {

                System.arraycopy(
                    fullSequence[t],
                    0,
                    input[t],
                    0,
                    FEATURES
                );
            }


            samples.add(
                new Sample(
                    input,
                    fullSequence[
                        SEQUENCE_LENGTH
                    ][5]
                )
            );
        }


        return samples;
    }


    public static void main(String[] args) {

        List<Sample> samples =
            generate(
                1000,
                20261122L
            );


        if (samples.size() != 1000) {

            throw new IllegalStateException(
                "Stream sample count failed."
            );
        }


        Sample first =
            samples.get(0);


        if (first.sequence.length
                    != SEQUENCE_LENGTH
                || first.sequence[0].length
                    != FEATURES) {

            throw new IllegalStateException(
                "Stream tensor shape failed."
            );
        }


        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE STREAM DATASET — JAVA"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Samples         : "
            + samples.size()
        );

        System.out.println(
            "Sequence length : "
            + SEQUENCE_LENGTH
        );

        System.out.println(
            "Features/step   : "
            + FEATURES
        );

        System.out.println(
            "Target          : next-step purity"
        );

        System.out.println(
            "Random seed     : 20261122"
        );

        System.out.println(
            "Real timestamps : NO "
            + "(simulated temporal stream)"
        );

        System.out.println();
        System.out.println(
            "WASTE STREAM DATASET: PASS"
        );
    }
}
