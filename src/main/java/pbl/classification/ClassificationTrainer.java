package pbl.classification;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

import ai.djl.Model;
import ai.djl.metric.Metrics;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.EasyTrain;
import ai.djl.training.Trainer;
import ai.djl.training.dataset.RandomAccessDataset;
import ai.djl.training.dataset.Record;
import ai.djl.training.evaluator.Accuracy;
import ai.djl.training.listener.TrainingListener;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.util.Progress;

public class ClassificationTrainer {

    private static final int BATCH_SIZE = 32;
    private static final int EPOCHS = 10;

    private static final Path DATA_ROOT =
        Paths.get("data/model_data/classification");

    /*
     * Class order is fixed across the project.
     */
    private static final String[] CLASSES =
        WasteCnn.CLASS_NAMES;


    private static class Sample {

        private final Path imagePath;
        private final int label;

        Sample(Path imagePath, int label) {
            this.imagePath = imagePath;
            this.label = label;
        }
    }


    /*
     * Custom Java dataset.
     *
     * This allows us to combine several frozen folds
     * without copying or duplicating image files.
     */
    private static class WasteDataset
            extends RandomAccessDataset {

        private final List<Sample> samples;

        WasteDataset(
                List<Sample> samples,
                int batchSize,
                boolean shuffle) {

            super(
                new WasteDatasetBuilder()
                    .setSampling(
                        batchSize,
                        shuffle
                    )
            );

            this.samples = samples;
        }


        @Override
        public Record get(
                NDManager manager,
                long index)
                throws IOException {

            Sample sample =
                samples.get((int) index);

            Image image =
                ImageFactory.getInstance()
                    .fromFile(sample.imagePath);

            image =
                image.resize(
                    WasteCnn.IMAGE_SIZE,
                    WasteCnn.IMAGE_SIZE,
                    true
                );

            NDArray data =
                image.toNDArray(
                    manager,
                    Image.Flag.COLOR
                );

            /*
             * DJL image tensor:
             * H x W x C
             *
             * CNN expects:
             * C x H x W
             */
            data =
                data.transpose(2, 0, 1)
                    .toType(
                        ai.djl.ndarray.types.DataType.FLOAT32,
                        false
                    )
                    .div(255.0f);

            NDArray label =
                manager.create(
                    new long[] {
                        sample.label
                    }
                );

            return new Record(
                new NDList(data),
                new NDList(label)
            );
        }


        @Override
        protected long availableSize() {
            return samples.size();
        }


        @Override
        public void prepare(Progress progress) {
            // Images are already prepared in Part 2.
        }
    }


    /*
     * Minimal builder required by DJL's
     * RandomAccessDataset.
     */
    private static class WasteDatasetBuilder
            extends RandomAccessDataset.BaseBuilder<
                WasteDatasetBuilder> {

        @Override
        protected WasteDatasetBuilder self() {
            return this;
        }
    }


    private static List<Sample> loadSamples(
            int... folds)
            throws IOException {

        List<Sample> samples =
            new ArrayList<>();

        for (int fold : folds) {

            /*
             * Fold 4 is the final held-out test set.
             * Development code is not allowed to load it.
             */
            if (fold == 4) {

                throw new IllegalArgumentException(
                    "Fold 4 is LOCKED and cannot "
                    + "be loaded by CnnTrainer."
                );
            }

            Path foldRoot =
                DATA_ROOT.resolve(
                    "fold" + fold
                );

            if (!Files.isDirectory(foldRoot)) {

                throw new IllegalStateException(
                    "Missing fold directory: "
                    + foldRoot
                );
            }

            for (int classIndex = 0;
                 classIndex < CLASSES.length;
                 classIndex++) {

                Path classDirectory =
                    foldRoot.resolve(
                        CLASSES[classIndex]
                    );

                if (!Files.isDirectory(
                        classDirectory)) {

                    throw new IllegalStateException(
                        "Missing class directory: "
                        + classDirectory
                    );
                }

                final int label =
                    classIndex;

                try (var files =
                        Files.list(
                            classDirectory
                        )) {

                    files
                        .filter(
                            Files::isRegularFile
                        )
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
        }

        return samples;
    }


    private static void printClassCounts(
            String title,
            List<Sample> samples) {

        int[] counts =
            new int[CLASSES.length];

        for (Sample sample : samples) {
            counts[sample.label]++;
        }

        System.out.println();
        System.out.println(title);

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            System.out.printf(
                "%-18s %d%n",
                CLASSES[i],
                counts[i]
            );
        }
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE RESNET18 — CLASSIFICATION EXPERIMENT"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Training   : folds 0, 1, 2"
        );

        System.out.println(
            "Validation : fold 3"
        );

        System.out.println(
            "Final test : fold 4 LOCKED"
        );

        System.out.println(
            "Image size : 128 x 128 RGB"
        );

        System.out.println(
            "Batch size : " + BATCH_SIZE
        );

        System.out.println(
            "Epochs     : " + EPOCHS
        );


        List<Sample> trainingSamples =
            loadSamples(0, 1, 2);

        List<Sample> validationSamples =
            loadSamples(3);


        System.out.println();

        System.out.println(
            "Training samples   : "
            + trainingSamples.size()
        );

        System.out.println(
            "Validation samples : "
            + validationSamples.size()
        );

        System.out.println(
            "Test samples loaded: 0"
        );


        if (trainingSamples.size() != 2880) {

            throw new IllegalStateException(
                "Expected 2880 training samples, found "
                + trainingSamples.size()
            );
        }

        if (validationSamples.size() != 939) {

            throw new IllegalStateException(
                "Expected 939 validation samples, found "
                + validationSamples.size()
            );
        }


        printClassCounts(
            "TRAINING CLASS COUNTS",
            trainingSamples
        );

        printClassCounts(
            "VALIDATION CLASS COUNTS",
            validationSamples
        );


        WasteDataset trainingData =
            new WasteDataset(
                trainingSamples,
                BATCH_SIZE,
                true
            );

        WasteDataset validationData =
            new WasteDataset(
                validationSamples,
                BATCH_SIZE,
                false
            );


        /*
         * Verify one sample BEFORE training.
         */
        try (NDManager manager =
                NDManager.newBaseManager()) {

            Record first =
                trainingData.get(
                    manager,
                    0
                );

            Shape dataShape =
                first.getData()
                    .head()
                    .getShape();

            Shape labelShape =
                first.getLabels()
                    .head()
                    .getShape();

            System.out.println();
            System.out.println(
                "Single image tensor : "
                + dataShape
            );

            System.out.println(
                "Single label tensor : "
                + labelShape
            );

            if (!dataShape.equals(
                    new Shape(
                        3,
                        WasteCnn.IMAGE_SIZE,
                        WasteCnn.IMAGE_SIZE
                    ))) {

                throw new IllegalStateException(
                    "Unexpected image tensor shape: "
                    + dataShape
                );
            }

            System.out.println(
                "DATASET CHECK: PASS"
            );
        }


        Tracker learningRate =
            Tracker.fixed(0.001f);

        Optimizer optimizer =
            Optimizer.adam()
                .optLearningRateTracker(
                    learningRate
                )
                .build();


        DefaultTrainingConfig config =
            new DefaultTrainingConfig(
                Loss.softmaxCrossEntropyLoss()
            )
            .optOptimizer(optimizer)
            .addEvaluator(
                new Accuracy()
            )
            .addTrainingListeners(
                TrainingListener.Defaults.logging()
            );


        try (Model model =
                Model.newInstance(
                    "waste-resnet18"
                )) {

            model.setBlock(
                WasteResNet.createNetwork()
            );

            try (Trainer trainer =
                    model.newTrainer(config)) {

                trainer.initialize(
                    new Shape(
                        BATCH_SIZE,
                        3,
                        WasteCnn.IMAGE_SIZE,
                        WasteCnn.IMAGE_SIZE
                    )
                );

                trainer.setMetrics(
                    new Metrics()
                );

                System.out.println();
                System.out.println(
                    "Starting ResNet-18 training..."
                );

                EasyTrain.fit(
                    trainer,
                    EPOCHS,
                    trainingData,
                    validationData
                );

                Path modelDirectory =
                    Paths.get(
                        "models/resnet18"
                    );

                Files.createDirectories(
                    modelDirectory
                );

                model.setProperty(
                    "Epochs",
                    String.valueOf(EPOCHS)
                );

                model.setProperty(
                    "ImageSize",
                    String.valueOf(
                        WasteCnn.IMAGE_SIZE
                    )
                );

                model.setProperty(
                    "DevelopmentTrain",
                    "fold0,fold1,fold2"
                );

                model.setProperty(
                    "DevelopmentValidation",
                    "fold3"
                );

                model.setProperty(
                    "HeldOutTest",
                    "fold4"
                );

                model.save(
                    modelDirectory,
                    "waste-resnet18"
                );

                System.out.println();
                System.out.println(
                    "Training completed."
                );

                System.out.println(
                    "Model saved: "
                    + modelDirectory
                );

                System.out.println(
                    "Fold 4 remained untouched."
                );

                System.out.println(
                    "RESNET18 TRAINING: PASS"
                );
            }
        }
    }
}
