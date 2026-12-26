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

public final class YoloSmokeTest {

    private static final int INPUT_SIZE = 640;

    private static final Path MODEL =
        Paths.get(
            "models/yolo-smoke-test/yolov5su.torchscript"
        );

    /*
     * Standard COCO 80-class order.
     * Used ONLY for compatibility testing.
     */
    private static final List<String> COCO_CLASSES =
        Arrays.asList(
            "person", "bicycle", "car", "motorcycle",
            "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant",
            "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep",
            "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork",
            "knife", "spoon", "bowl", "banana",
            "apple", "sandwich", "orange", "broccoli",
            "carrot", "hot dog", "pizza", "donut",
            "cake", "chair", "couch", "potted plant",
            "bed", "dining table", "toilet", "tv",
            "laptop", "mouse", "remote", "keyboard",
            "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book",
            "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush"
        );


    private YoloSmokeTest() {
    }


    private static Translator<Image, DetectedObjects>
            translator() {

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
                COCO_CLASSES
            )
            .optThreshold(
                0.25f
            )
            .optNmsThreshold(
                0.45f
            )
            .build();
    }

    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " YOLO TORCHSCRIPT — JAVA SMOKE TEST"
        );

        System.out.println(
            "======================================"
        );


        if (!Files.exists(MODEL)) {

            throw new IllegalStateException(
                "Model missing: " + MODEL
            );
        }


        System.out.println(
            "Model   : " + MODEL
        );

        System.out.println(
            "Classes : " + COCO_CLASSES.size()
        );

        System.out.println(
            "Input   : 640 x 640"
        );


        Criteria<Image, DetectedObjects> criteria =
            Criteria.builder()
                .setTypes(
                    Image.class,
                    DetectedObjects.class
                )
                .optEngine(
                    "PyTorch"
                )
                .optModelPath(
                    MODEL
                )
                .optTranslator(
                    translator()
                )
                .build();


        try (ZooModel<Image, DetectedObjects> model =
                    criteria.loadModel()) {

            System.out.println();
            System.out.println(
                "TorchScript model loaded by DJL."
            );

            System.out.println(
                "Engine: "
                + model.getNDManager()
                    .getEngine()
                    .getEngineName()
            );


            if (args.length == 0) {

                System.out.println();
                System.out.println(
                    "YOLO JAVA MODEL LOAD: PASS"
                );

                System.out.println(
                    "Inference test: provide image path"
                );

                return;
            }


            Path imagePath =
                Paths.get(args[0]);

            if (!Files.exists(imagePath)) {

                throw new IllegalArgumentException(
                    "Image missing: " + imagePath
                );
            }


            Image image =
                ImageFactory.getInstance()
                    .fromFile(imagePath);


            try (Predictor<Image, DetectedObjects> predictor =
                    model.newPredictor()) {

                /*
                 * Warm-up call is deliberately omitted
                 * from the first compatibility test.
                 */
                long start =
                    System.nanoTime();

                DetectedObjects result =
                    predictor.predict(image);

                long elapsed =
                    System.nanoTime() - start;

                double ms =
                    elapsed / 1_000_000.0;


                System.out.println();
                System.out.println(
                    "===== DETECTIONS ====="
                );

                System.out.println(result);

                System.out.printf(
                    "Inference time : %.2f ms%n",
                    ms
                );

                if (ms > 0.0) {

                    System.out.printf(
                        "Approx FPS     : %.2f%n",
                        1000.0 / ms
                    );
                }

                System.out.println();
                System.out.println(
                    "YOLO JAVA INFERENCE: PASS"
                );
            }
        }
    }
}
