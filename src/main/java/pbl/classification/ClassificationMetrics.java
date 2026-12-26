package pbl.classification;

import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.translate.NoBatchifyTranslator;
import ai.djl.translate.TranslatorContext;

public class ClassificationMetrics {

    private static final int IMAGE_SIZE =
        WasteCnn.IMAGE_SIZE;

    private static final String[] CLASSES =
        WasteCnn.CLASS_NAMES;

    private static final Path DATA_ROOT =
        Paths.get("data/model_data/classification");

    private static final Path RESULTS_ROOT =
        Paths.get("results/metrics");


    private static class Sample {

        Path image;
        int actual;

        Sample(Path image, int actual) {
            this.image = image;
            this.actual = actual;
        }
    }


    /*
     * Development evaluator intentionally allows
     * Fold 3 only.
     *
     * Fold 4 remains inaccessible until final testing.
     */
    private static List<Sample> loadEvaluationSamples(String foldName)
            throws Exception {

        List<Sample> samples =
            new ArrayList<>();

        Path foldRoot =
            DATA_ROOT.resolve(foldName);

        for (int classIndex = 0;
             classIndex < CLASSES.length;
             classIndex++) {

            Path classDirectory =
                foldRoot.resolve(
                    CLASSES[classIndex]
                );

            if (!Files.isDirectory(classDirectory)) {

                throw new IllegalStateException(
                    "Missing validation directory: "
                    + classDirectory
                );
            }

            final int label =
                classIndex;

            try (var files =
                    Files.list(classDirectory)) {

                files
                    .filter(Files::isRegularFile)
                    .filter(path -> {

                        String name =
                            path.getFileName()
                                .toString()
                                .toLowerCase();

                        return name.endsWith(".jpg")
                            || name.endsWith(".jpeg")
                            || name.endsWith(".png");
                    })
                    .sorted(
                        Comparator.comparing(
                            path ->
                                path.getFileName()
                                    .toString()
                        )
                    )
                    .forEach(
                        path ->
                            samples.add(
                                new Sample(
                                    path,
                                    label
                                )
                            )
                    );
            }
        }

        return samples;
    }


    private static class ImageTranslator
            implements NoBatchifyTranslator<Path, float[]> {

        @Override
        public NDList processInput(
                TranslatorContext context,
                Path input)
                throws Exception {

            Image image =
                ImageFactory.getInstance()
                    .fromFile(input);

            image =
                image.resize(
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                    true
                );

            NDArray data =
                image.toNDArray(
                    context.getNDManager(),
                    Image.Flag.COLOR
                );

            data =
                data.transpose(2, 0, 1)
                    .toType(
                        DataType.FLOAT32,
                        false
                    )
                    .div(255.0f);

            /*
             * Predictor expects a batch dimension.
             */
            data =
                data.expandDims(0);

            return new NDList(data);
        }


        @Override
        public float[] processOutput(
                TranslatorContext context,
                NDList list) {

            NDArray logits =
                list.singletonOrThrow();

            NDArray probabilities =
                logits.softmax(1);

            return probabilities
                .squeeze(0)
                .toFloatArray();
        }
    }


    private static int argmax(float[] values) {

        int best = 0;

        for (int i = 1;
             i < values.length;
             i++) {

            if (values[i] > values[best]) {
                best = i;
            }
        }

        return best;
    }


    private static double safeDivide(
            double numerator,
            double denominator) {

        if (denominator == 0.0) {
            return 0.0;
        }

        return numerator / denominator;
    }


    public static void main(String[] args)
            throws Exception {

        String experiment =
            args.length == 0
            ? "baseline"
            : args[0].toLowerCase();

        boolean finalTest =
            "resnet18-final".equals(experiment);

        String evaluationFold =
            finalTest ? "fold4" : "fold3";

        if (finalTest) {
            experiment = "resnet18";
        }

        String modelName;
        Path modelRoot;

        switch (experiment) {

            case "baseline":
                modelName =
                    "waste-cnn-baseline";

                modelRoot =
                    Paths.get(
                        "models/cnn-baseline"
                    );
                break;

            case "resnet18":
                modelName = "waste-resnet18";
                modelRoot = Paths.get("models/resnet18");
                break;

            case "balanced":
                modelName =
                    "waste-cnn-balanced";

                modelRoot =
                    Paths.get(
                        "models/cnn-balanced"
                    );
                break;

            default:
                throw new IllegalArgumentException(
                    "Use: baseline or balanced"
                );
        }

        System.out.println(
            "======================================"
        );

        System.out.println(
            " CNN " + experiment.toUpperCase() + " — VALIDATION METRICS"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Evaluation fold : "
            + evaluationFold
        );

        System.out.println(
            finalTest
                ? "Mode            : FINAL HELD-OUT TEST"
                : "Fold 4          : LOCKED"
        );


        List<Sample> samples =
            loadEvaluationSamples(
                evaluationFold
            );

        int expectedSamples =
            finalTest ? 965 : 939;

        if (samples.size() != expectedSamples) {

            throw new IllegalStateException(
                "Expected "
                + expectedSamples
                + " samples, found "
                + samples.size()
            );
        }

        System.out.println(
            "Validation samples: "
            + samples.size()
        );


        int[][] confusion =
            new int[CLASSES.length][CLASSES.length];

        int correct = 0;


        try (Model model =
                Model.newInstance("waste-cnn")) {

            if ("resnet18".equals(experiment)) {

                model.setBlock(
                    WasteResNet.createNetwork()
                );

            } else {

                model.setBlock(
                    WasteCnn.createNetwork()
                );
            }

            model.load(
                modelRoot,
                modelName
            );

            try (Predictor<Path, float[]> predictor =
                    model.newPredictor(
                        new ImageTranslator()
                    )) {

                int processed = 0;

                for (Sample sample : samples) {

                    float[] probabilities =
                        predictor.predict(
                            sample.image
                        );

                    int predicted =
                        argmax(probabilities);

                    confusion
                        [sample.actual]
                        [predicted]++;

                    if (predicted
                            == sample.actual) {

                        correct++;
                    }

                    processed++;

                    if (processed % 100 == 0
                            || processed
                            == samples.size()) {

                        System.out.printf(
                            "Evaluated %d / %d%n",
                            processed,
                            samples.size()
                        );
                    }
                }
            }
        }


        double accuracy =
            safeDivide(
                correct,
                samples.size()
            );


        double[] precision =
            new double[CLASSES.length];

        double[] recall =
            new double[CLASSES.length];

        double[] f1 =
            new double[CLASSES.length];

        double macroF1 = 0.0;


        for (int c = 0;
             c < CLASSES.length;
             c++) {

            int tp =
                confusion[c][c];

            int fp = 0;
            int fn = 0;

            for (int i = 0;
                 i < CLASSES.length;
                 i++) {

                if (i != c) {

                    fp += confusion[i][c];
                    fn += confusion[c][i];
                }
            }

            precision[c] =
                safeDivide(
                    tp,
                    tp + fp
                );

            recall[c] =
                safeDivide(
                    tp,
                    tp + fn
                );

            f1[c] =
                safeDivide(
                    2.0
                    * precision[c]
                    * recall[c],
                    precision[c]
                    + recall[c]
                );

            macroF1 += f1[c];
        }

        macroF1 /= CLASSES.length;


        System.out.println();
        System.out.println(
            "===== VALIDATION RESULTS ====="
        );

        System.out.printf(
            "Accuracy : %.4f%n",
            accuracy
        );

        System.out.printf(
            "Macro-F1 : %.4f%n",
            macroF1
        );


        System.out.println();
        System.out.printf(
            "%-18s %10s %10s %10s%n",
            "Class",
            "Precision",
            "Recall",
            "F1"
        );

        for (int c = 0;
             c < CLASSES.length;
             c++) {

            System.out.printf(
                "%-18s %10.4f %10.4f %10.4f%n",
                CLASSES[c],
                precision[c],
                recall[c],
                f1[c]
            );
        }


        System.out.println();
        System.out.println(
            "===== CONFUSION MATRIX ====="
        );

        System.out.println(
            "Rows = actual, columns = predicted"
        );

        System.out.printf(
            "%18s",
            ""
        );

        for (String className : CLASSES) {

            System.out.printf(
                "%10s",
                className.substring(
                    0,
                    Math.min(
                        8,
                        className.length()
                    )
                )
            );
        }

        System.out.println();

        for (int r = 0;
             r < CLASSES.length;
             r++) {

            System.out.printf(
                "%-18s",
                CLASSES[r]
            );

            for (int c = 0;
                 c < CLASSES.length;
                 c++) {

                System.out.printf(
                    "%10d",
                    confusion[r][c]
                );
            }

            System.out.println();
        }


        Files.createDirectories(
            RESULTS_ROOT
        );

        Path metricsFile =
            RESULTS_ROOT.resolve(
                "cnn_" + experiment + "_validation.csv"
            );

        try (BufferedWriter writer =
                Files.newBufferedWriter(
                    metricsFile
                )) {

            writer.write(
                "class,precision,recall,f1"
            );

            writer.newLine();

            for (int c = 0;
                 c < CLASSES.length;
                 c++) {

                writer.write(
                    CLASSES[c]
                    + ","
                    + precision[c]
                    + ","
                    + recall[c]
                    + ","
                    + f1[c]
                );

                writer.newLine();
            }

            writer.write(
                "OVERALL_ACCURACY,"
                + accuracy
                + ",,"
            );

            writer.newLine();

            writer.write(
                "MACRO_F1,"
                + macroF1
                + ",,"
            );

            writer.newLine();
        }


        Path matrixFile =
            RESULTS_ROOT.resolve(
                "cnn_" + experiment + "_confusion.csv"
            );

        try (BufferedWriter writer =
                Files.newBufferedWriter(
                    matrixFile
                )) {

            writer.write("actual");

            for (String className : CLASSES) {

                writer.write(
                    "," + className
                );
            }

            writer.newLine();

            for (int r = 0;
                 r < CLASSES.length;
                 r++) {

                writer.write(
                    CLASSES[r]
                );

                for (int c = 0;
                     c < CLASSES.length;
                     c++) {

                    writer.write(
                        ","
                        + confusion[r][c]
                    );
                }

                writer.newLine();
            }
        }


        System.out.println();
        System.out.println(
            "Metrics saved: "
            + metricsFile
        );

        System.out.println(
            "Confusion matrix saved: "
            + matrixFile
        );

        System.out.println(
            finalTest
                ? "Fold 4 used exactly for final evaluation."
                : "Fold 4 remained untouched."
        );

        System.out.println(
            "CNN " + experiment.toUpperCase() + " EVALUATION: PASS"
        );
    }
}
