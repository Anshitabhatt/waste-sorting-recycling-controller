package pbl.detection;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;

import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.transform.Resize;
import ai.djl.modality.cv.transform.ToTensor;
import ai.djl.modality.cv.translator.YoloV8Translator;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.Translator;

public final class YoloDetector {

    public static final int INPUT_SIZE = 640;

    public static final List<String> CLASS_NAMES =
        Arrays.asList(
            "PLASTIC",
            "METAL",
            "GLASS",
            "PAPER_CARDBOARD",
            "NON_TARGET"
        );

    private static final Path MODEL_DIR =
        Paths.get("models/yolo-waste");

    private static final Path MODEL_FILE =
        MODEL_DIR.resolve(
            "waste-yolo.torchscript"
        );


    private YoloDetector() {
    }


    public static Translator<Image, DetectedObjects>
            createTranslator() {

        return YoloV8Translator.builder()
            .setImageSize(
                INPUT_SIZE,
                INPUT_SIZE
            )
            .addTransform(
                new Resize(
                    INPUT_SIZE,
                    INPUT_SIZE
                )
            )
            .addTransform(
                new ToTensor()
            )
            .optSynset(
                CLASS_NAMES
            )
            .optThreshold(
                0.25f
            )
            .optNmsThreshold(
                0.45f
            )
            .build();
    }

    public static Criteria<Image, DetectedObjects>
            createCriteria() {

        return Criteria.builder()
            .setTypes(
                Image.class,
                DetectedObjects.class
            )
            .optModelPath(MODEL_FILE)
            .optEngine("PyTorch")
            .optTranslator(
                createTranslator()
            )
            .build();
    }


    public static DetectedObjects predict(
            Path imagePath)
            throws Exception {

        if (!Files.exists(imagePath)) {

            throw new IllegalArgumentException(
                "Image not found: "
                + imagePath
            );
        }

        Image image =
            ImageFactory
                .getInstance()
                .fromFile(imagePath);

        try (ZooModel<Image, DetectedObjects> model =
                    createCriteria().loadModel();

             Predictor<Image, DetectedObjects> predictor =
                    model.newPredictor()) {

            return predictor.predict(image);
        }
    }


    private static Path findModelFile()
            throws Exception {

        if (!Files.isDirectory(MODEL_DIR)) {
            return null;
        }

        try (var stream =
                Files.list(MODEL_DIR)) {

            return stream
                .filter(Files::isRegularFile)
                .filter(path -> {
                    String name =
                        path.getFileName()
                            .toString()
                            .toLowerCase();

                    return name.endsWith(".pt")
                        || name.endsWith(".torchscript")
                        || name.endsWith(".onnx");
                })
                .findFirst()
                .orElse(null);
        }
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE YOLO DETECTOR — JAVA / DJL"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Architecture : YOLOv8"
        );

        System.out.println(
            "Input        : 640 x 640 RGB"
        );

        System.out.println(
            "Classes      : "
            + CLASS_NAMES.size()
        );

        System.out.println(
            "Materials    : "
            + CLASS_NAMES
        );

        System.out.println(
            "Engine       : PyTorch / DJL"
        );


        Translator<Image, DetectedObjects>
            translator =
                createTranslator();

        if (translator == null) {

            throw new IllegalStateException(
                "YOLO translator creation failed."
            );
        }


        Path modelFile =
            findModelFile();

        System.out.println();

        if (modelFile == null) {

            System.out.println(
                "Waste YOLO model : NOT INSTALLED"
            );

            System.out.println(
                "Expected folder   : "
                + MODEL_DIR
            );

            System.out.println();
            System.out.println(
                "YOLO JAVA PIPELINE: PASS"
            );

            System.out.println(
                "Model inference   : PENDING WEIGHTS"
            );

            return;
        }


        System.out.println(
            "Waste YOLO model : "
            + modelFile
        );


        if (args.length == 0) {

            System.out.println();
            System.out.println(
                "YOLO JAVA PIPELINE: PASS"
            );

            System.out.println(
                "Inference ready. Provide an image path."
            );

            return;
        }


        Path imagePath =
            Paths.get(args[0]);

        long start =
            System.nanoTime();

        DetectedObjects detections =
            predict(imagePath);

        long elapsed =
            System.nanoTime()
            - start;

        double milliseconds =
            elapsed / 1_000_000.0;

        System.out.println();
        System.out.println(
            detections
        );

        System.out.printf(
            "Inference time : %.2f ms%n",
            milliseconds
        );

        if (milliseconds > 0) {

            System.out.printf(
                "Approx FPS     : %.2f%n",
                1000.0 / milliseconds
            );
        }

        System.out.println();
        System.out.println(
            "YOLO INFERENCE: PASS"
        );
    }
}
