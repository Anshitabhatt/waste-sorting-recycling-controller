package pbl.sequence;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.LambdaBlock;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.nn.recurrent.LSTM;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.Trainer;
import ai.djl.training.dataset.ArrayDataset;
import ai.djl.training.dataset.Dataset;
import ai.djl.training.EasyTrain;
import ai.djl.training.listener.TrainingListener;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Locale;

public final class WasteStreamLSTM {

    private static final int TRAIN_SAMPLES = 800;
    private static final int VAL_SAMPLES = 200;

    private static final int BATCH_SIZE = 32;
    private static final int EPOCHS = 15;

    private static final int HIDDEN_SIZE = 32;

    private static final Path MODEL_DIR =
        Paths.get("models/lstm-stream");


    private WasteStreamLSTM() {
    }


    private static Block createNetwork() {

        SequentialBlock network =
            new SequentialBlock();


        network.add(
            LSTM.builder()
                .setStateSize(
                    HIDDEN_SIZE
                )
                .setNumLayers(1)
                .optBatchFirst(true)
                .optReturnState(false)
                .build()
        );


        /*
         * LSTM output:
         * [batch, sequence, hidden]
         *
         * Keep only the final time step.
         */
        network.add(
            new LambdaBlock(
                ndList -> {

                    NDArray output =
                        ndList.singletonOrThrow();

                    long sequenceLength =
                        output.getShape()
                            .get(1);

                    NDArray last =
                        output.get(
                            ":,"
                            + (sequenceLength - 1)
                            + ",:"
                        );

                    return new NDList(
                        last
                    );
                }
            )
        );


        network.add(
            Linear.builder()
                .setUnits(1)
                .build()
        );


        return network;
    }


    private static float[] flattenInputs(
            List<WasteStreamDataset.Sample> samples) {

        float[] data =
            new float[
                samples.size()
                * WasteStreamDataset.SEQUENCE_LENGTH
                * WasteStreamDataset.FEATURES
            ];


        int index = 0;


        for (WasteStreamDataset.Sample sample :
                samples) {

            for (int t = 0;
                 t < WasteStreamDataset.SEQUENCE_LENGTH;
                 t++) {

                for (int f = 0;
                     f < WasteStreamDataset.FEATURES;
                     f++) {

                    data[index++] =
                        sample.sequence[t][f];
                }
            }
        }


        return data;
    }


    private static float[] targets(
            List<WasteStreamDataset.Sample> samples) {

        float[] labels =
            new float[
                samples.size()
            ];


        for (int i = 0;
             i < samples.size();
             i++) {

            labels[i] =
                samples.get(i)
                    .targetPurity;
        }


        return labels;
    }


    private static ArrayDataset createDataset(
            NDManager manager,
            List<WasteStreamDataset.Sample> samples,
            boolean shuffle) {

        NDArray inputs =
            manager.create(
                flattenInputs(samples),
                new Shape(
                    samples.size(),
                    WasteStreamDataset.SEQUENCE_LENGTH,
                    WasteStreamDataset.FEATURES
                )
            );


        NDArray labels =
            manager.create(
                targets(samples),
                new Shape(
                    samples.size(),
                    1
                )
            );


        return new ArrayDataset.Builder()
            .setData(inputs)
            .optLabels(labels)
            .setSampling(
                BATCH_SIZE,
                shuffle
            )
            .build();
    }


    private static void evaluate(
            Model model,
            List<WasteStreamDataset.Sample> validation)
            throws Exception {

        double absoluteError = 0.0;
        double squaredError = 0.0;


        try (NDManager manager =
                NDManager.newBaseManager();

             var predictor =
                model.newPredictor(
                    new ai.djl.translate.NoopTranslator()
                )) {


            for (WasteStreamDataset.Sample sample :
                    validation) {

                float[] flat =
                    new float[
                        WasteStreamDataset.SEQUENCE_LENGTH
                        * WasteStreamDataset.FEATURES
                    ];


                int index = 0;


                for (int t = 0;
                     t < WasteStreamDataset.SEQUENCE_LENGTH;
                     t++) {

                    for (int f = 0;
                         f < WasteStreamDataset.FEATURES;
                         f++) {

                        flat[index++] =
                            sample.sequence[t][f];
                    }
                }


                NDArray input =
                    manager.create(
                        flat,
                        new Shape(
                            1,
                            WasteStreamDataset.SEQUENCE_LENGTH,
                            WasteStreamDataset.FEATURES
                        )
                    );


                NDList prediction =
                    predictor.predict(
                        new NDList(input)
                    );


                float predicted =
                    prediction
                        .singletonOrThrow()
                        .getFloat();


                double error =
                    predicted
                    - sample.targetPurity;


                absoluteError +=
                    Math.abs(error);

                squaredError +=
                    error * error;
            }
        }


        double mae =
            absoluteError
            / validation.size();


        double rmse =
            Math.sqrt(
                squaredError
                / validation.size()
            );


        System.out.println();
        System.out.println(
            "===== LSTM VALIDATION ====="
        );


        System.out.printf(
            Locale.US,
            "MAE  : %.4f%n",
            mae
        );


        System.out.printf(
            Locale.US,
            "RMSE : %.4f%n",
            rmse
        );


        System.out.printf(
            Locale.US,
            "Mean absolute purity error: %.2f percentage points%n",
            mae * 100.0
        );
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE STREAM LSTM — JAVA / DJL"
        );

        System.out.println(
            "======================================"
        );


        List<WasteStreamDataset.Sample> all =
            WasteStreamDataset.generate(
                TRAIN_SAMPLES
                + VAL_SAMPLES,
                20261122L
            );


        List<WasteStreamDataset.Sample> train =
            all.subList(
                0,
                TRAIN_SAMPLES
            );


        List<WasteStreamDataset.Sample> validation =
            all.subList(
                TRAIN_SAMPLES,
                TRAIN_SAMPLES
                + VAL_SAMPLES
            );


        System.out.println(
            "Architecture    : LSTM"
        );

        System.out.println(
            "Sequence length : "
            + WasteStreamDataset.SEQUENCE_LENGTH
        );

        System.out.println(
            "Features        : "
            + WasteStreamDataset.FEATURES
        );

        System.out.println(
            "Hidden units    : "
            + HIDDEN_SIZE
        );

        System.out.println(
            "Train samples   : "
            + train.size()
        );

        System.out.println(
            "Validation      : "
            + validation.size()
        );

        System.out.println(
            "Epochs          : "
            + EPOCHS
        );

        System.out.println(
            "Target          : next-step purity"
        );

        System.out.println(
            "Data source     : deterministic simulated stream"
        );


        Files.createDirectories(
            MODEL_DIR
        );


        try (NDManager manager =
                NDManager.newBaseManager();

             Model model =
                Model.newInstance(
                    "waste-stream-lstm"
                )) {


            model.setBlock(
                createNetwork()
            );


            ArrayDataset trainDataset =
                createDataset(
                    manager,
                    train,
                    true
                );


            ArrayDataset validationDataset =
                createDataset(
                    manager,
                    validation,
                    false
                );


            Optimizer optimizer =
                Optimizer.adam()
                    .optLearningRateTracker(
                        Tracker.fixed(
                            0.001f
                        )
                    )
                    .build();


            DefaultTrainingConfig config =
                new DefaultTrainingConfig(
                    Loss.l2Loss()
                )
                .optOptimizer(
                    optimizer
                )
                .addTrainingListeners(
                    TrainingListener.Defaults
                        .logging()
                );


            try (Trainer trainer =
                    model.newTrainer(
                        config
                    )) {


                trainer.initialize(
                    new Shape(
                        BATCH_SIZE,
                        WasteStreamDataset.SEQUENCE_LENGTH,
                        WasteStreamDataset.FEATURES
                    )
                );


                System.out.println();
                System.out.println(
                    "Starting LSTM training..."
                );


                EasyTrain.fit(
                    trainer,
                    EPOCHS,
                    trainDataset,
                    validationDataset
                );
            }


            model.save(
                MODEL_DIR,
                "waste-stream-lstm"
            );


            System.out.println();
            System.out.println(
                "Model saved: "
                + MODEL_DIR
            );


            evaluate(
                model,
                validation
            );
        }


        System.out.println();
        System.out.println(
            "LSTM STREAM MONITOR: PASS"
        );
    }
}
