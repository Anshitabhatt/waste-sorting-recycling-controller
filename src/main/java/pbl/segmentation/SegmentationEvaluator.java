package pbl.segmentation;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.awt.Polygon;
import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import javax.imageio.ImageIO;

import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.BoundingBox;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.Mask;
import ai.djl.modality.cv.output.Rectangle;
import ai.djl.repository.zoo.ZooModel;

public final class SegmentationEvaluator {

    private static final int FINAL_FOLD = 4;

    private static final double MASK_THRESHOLD = 0.50;

    private static final Path CSV =
        Paths.get(
            "data/model_data/segmentation/annotations.csv"
        );

    private static final Path IMAGE_ROOT =
        Paths.get(
            "data/prepared/images"
        );

    private static final Path RESULTS =
        Paths.get(
            "results/metrics"
        );

    private static final ObjectMapper JSON =
        new ObjectMapper();

    private static final String[] CLASSES = {
        "PLASTIC",
        "METAL",
        "GLASS",
        "PAPER_CARDBOARD",
        "NON_TARGET"
    };


    private static final class GroundTruth {

        final int classId;
        final String segmentation;

        boolean matched;

        GroundTruth(
                int classId,
                String segmentation) {

            this.classId = classId;
            this.segmentation = segmentation;
        }
    }


    private static final class ImageRecord {

        final int imageId;
        final String fileName;

        final List<GroundTruth> objects =
            new ArrayList<>();

        ImageRecord(
                int imageId,
                String fileName) {

            this.imageId = imageId;
            this.fileName = fileName;
        }
    }


    private static final class MaskScore {

        final double iou;
        final double dice;

        MaskScore(
                double iou,
                double dice) {

            this.iou = iou;
            this.dice = dice;
        }
    }


    private SegmentationEvaluator() {
    }


    private static List<String> parseCsv(
            String line) {

        List<String> values =
            new ArrayList<>();

        StringBuilder current =
            new StringBuilder();

        boolean quoted = false;

        for (int i = 0;
             i < line.length();
             i++) {

            char ch =
                line.charAt(i);

            if (ch == '"') {

                if (quoted
                        && i + 1 < line.length()
                        && line.charAt(i + 1) == '"') {

                    current.append('"');
                    i++;

                } else {

                    quoted = !quoted;
                }

            } else if (ch == ','
                    && !quoted) {

                values.add(
                    current.toString()
                );

                current.setLength(0);

            } else {

                current.append(ch);
            }
        }

        values.add(
            current.toString()
        );

        return values;
    }


    private static int classId(
            String name) {

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            if (CLASSES[i].equals(name)) {
                return i;
            }
        }

        return -1;
    }


    private static Map<Integer, ImageRecord>
            loadFinalFold()
            throws Exception {

        Map<Integer, ImageRecord> images =
            new LinkedHashMap<>();


        try (BufferedReader reader =
                Files.newBufferedReader(CSV)) {

            String header =
                reader.readLine();

            if (header == null) {

                throw new IllegalStateException(
                    "Segmentation CSV is empty."
                );
            }


            String line;

            while ((line =
                    reader.readLine()) != null) {

                if (line.isBlank()) {
                    continue;
                }


                List<String> p =
                    parseCsv(line);


                if (p.size() != 6) {

                    throw new IllegalStateException(
                        "Unexpected segmentation CSV row."
                    );
                }


                int imageId =
                    Integer.parseInt(
                        p.get(1)
                    );

                String fileName =
                    p.get(2);

                int fold =
                    Integer.parseInt(
                        p.get(3)
                    );


                if (fold != FINAL_FOLD) {
                    continue;
                }


                String material =
                    p.get(4);

                int classId =
                    classId(material);


                if (classId < 0) {

                    throw new IllegalStateException(
                        "Unknown class: "
                        + material
                    );
                }


                ImageRecord image =
                    images.computeIfAbsent(
                        imageId,
                        id ->
                            new ImageRecord(
                                id,
                                fileName
                            )
                    );


                image.objects.add(
                    new GroundTruth(
                        classId,
                        p.get(5)
                    )
                );
            }
        }


        return images;
    }


    private static boolean[] groundTruthMask(
            GroundTruth gt,
            int width,
            int height)
            throws Exception {

        boolean[] mask =
            new boolean[
                width * height
            ];


        JsonNode segmentation =
            JSON.readTree(
                gt.segmentation
            );


        for (JsonNode polygonNode :
                segmentation) {

            int points =
                polygonNode.size() / 2;


            int[] xs =
                new int[points];

            int[] ys =
                new int[points];


            for (int i = 0;
                 i < points;
                 i++) {

                xs[i] =
                    (int) Math.round(
                        polygonNode
                            .get(i * 2)
                            .asDouble()
                    );

                ys[i] =
                    (int) Math.round(
                        polygonNode
                            .get(i * 2 + 1)
                            .asDouble()
                    );
            }


            Polygon polygon =
                new Polygon(
                    xs,
                    ys,
                    points
                );


            java.awt.Rectangle bounds =
                polygon.getBounds();


            int minX =
                Math.max(
                    0,
                    bounds.x
                );

            int minY =
                Math.max(
                    0,
                    bounds.y
                );

            int maxX =
                Math.min(
                    width,
                    bounds.x
                    + bounds.width
                    + 1
                );

            int maxY =
                Math.min(
                    height,
                    bounds.y
                    + bounds.height
                    + 1
                );


            for (int y = minY;
                 y < maxY;
                 y++) {

                for (int x = minX;
                     x < maxX;
                     x++) {

                    if (polygon.contains(
                            x + 0.5,
                            y + 0.5)) {

                        mask[
                            y * width + x
                        ] = true;
                    }
                }
            }
        }


        return mask;
    }


    private static boolean[] predictedMask(
            Mask mask,
            Rectangle bounds,
            int imageWidth,
            int imageHeight) {

        boolean[] output =
            new boolean[
                imageWidth
                * imageHeight
            ];


        float[][] probabilities =
            mask.getProbDist();


        if (probabilities == null
                || probabilities.length == 0
                || probabilities[0].length == 0) {

            return output;
        }


        int maskHeight =
            probabilities.length;

        int maskWidth =
            probabilities[0].length;


        /*
         * DJL YOLO segmentation normally returns
         * the mask associated with the detected
         * instance. Map it into original-image
         * coordinates using the detection bounds.
         */
        double bx;
        double by;
        double bw;
        double bh;


        if (bounds.getX() <= 1.0
                && bounds.getY() <= 1.0
                && bounds.getWidth() <= 1.0
                && bounds.getHeight() <= 1.0) {

            bx =
                bounds.getX()
                * imageWidth;

            by =
                bounds.getY()
                * imageHeight;

            bw =
                bounds.getWidth()
                * imageWidth;

            bh =
                bounds.getHeight()
                * imageHeight;

        } else {

            bx =
                bounds.getX()
                * imageWidth
                / WasteSegmenter.INPUT_SIZE;

            by =
                bounds.getY()
                * imageHeight
                / WasteSegmenter.INPUT_SIZE;

            bw =
                bounds.getWidth()
                * imageWidth
                / WasteSegmenter.INPUT_SIZE;

            bh =
                bounds.getHeight()
                * imageHeight
                / WasteSegmenter.INPUT_SIZE;
        }


        /*
         * If DJL explicitly marks this as a
         * full-image mask, map across the
         * entire original image instead.
         */
        if (mask.isFullImageMask()) {

            bx = 0.0;
            by = 0.0;
            bw = imageWidth;
            bh = imageHeight;
        }


        int xStart =
            Math.max(
                0,
                (int) Math.floor(bx)
            );

        int yStart =
            Math.max(
                0,
                (int) Math.floor(by)
            );

        int xEnd =
            Math.min(
                imageWidth,
                (int) Math.ceil(
                    bx + bw
                )
            );

        int yEnd =
            Math.min(
                imageHeight,
                (int) Math.ceil(
                    by + bh
                )
            );


        if (xEnd <= xStart
                || yEnd <= yStart) {

            return output;
        }


        for (int y = yStart;
             y < yEnd;
             y++) {

            double relativeY =
                (y - by)
                / Math.max(
                    bh,
                    1.0
                );


            int my =
                Math.min(
                    maskHeight - 1,
                    Math.max(
                        0,
                        (int) Math.floor(
                            relativeY
                            * maskHeight
                        )
                    )
                );


            for (int x = xStart;
                 x < xEnd;
                 x++) {

                double relativeX =
                    (x - bx)
                    / Math.max(
                        bw,
                        1.0
                    );


                int mx =
                    Math.min(
                        maskWidth - 1,
                        Math.max(
                            0,
                            (int) Math.floor(
                                relativeX
                                * maskWidth
                            )
                        )
                    );


                if (probabilities[my][mx]
                        >= MASK_THRESHOLD) {

                    output[
                        y * imageWidth + x
                    ] = true;
                }
            }
        }


        return output;
    }


    private static MaskScore compareMasks(
            boolean[] predicted,
            boolean[] truth) {

        long intersection = 0;
        long union = 0;

        long predictedArea = 0;
        long truthArea = 0;


        for (int i = 0;
             i < predicted.length;
             i++) {

            boolean p =
                predicted[i];

            boolean t =
                truth[i];


            if (p) {
                predictedArea++;
            }

            if (t) {
                truthArea++;
            }

            if (p && t) {
                intersection++;
            }

            if (p || t) {
                union++;
            }
        }


        double iou =
            union == 0
            ? 0.0
            : intersection
              / (double) union;


        double dice =
            predictedArea + truthArea == 0
            ? 0.0
            : 2.0
              * intersection
              / (double)
                (predictedArea
                 + truthArea);


        return new MaskScore(
            iou,
            dice
        );
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " SEGMENTATION FINAL EVALUATION"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Model     : frozen YOLO11n-seg"
        );

        System.out.println(
            "Test fold : 4 FINAL HELD-OUT"
        );


        Map<Integer, ImageRecord> images =
            loadFinalFold();


        int totalObjects = 0;


        for (ImageRecord image :
                images.values()) {

            totalObjects +=
                image.objects.size();
        }


        System.out.println(
            "Test images : "
            + images.size()
        );

        System.out.println(
            "Test objects: "
            + totalObjects
        );


        if (images.size() != 300
                || totalObjects != 965) {

            throw new IllegalStateException(
                "Fold-4 segmentation counts changed."
            );
        }


        double[] iouSum =
            new double[CLASSES.length];

        double[] diceSum =
            new double[CLASSES.length];

        int[] matchedCount =
            new int[CLASSES.length];

        int[] gtCount =
            new int[CLASSES.length];


        long totalInferenceNanos = 0L;

        int evaluated = 0;


        try (ZooModel<Image, DetectedObjects> model =
                    WasteSegmenter
                        .createCriteria()
                        .loadModel();

             Predictor<Image, DetectedObjects> predictor =
                    model.newPredictor()) {


            for (ImageRecord record :
                    images.values()) {

                Path imagePath =
                    IMAGE_ROOT.resolve(
                        record.fileName
                    );


                BufferedImage buffered =
                    ImageIO.read(
                        imagePath.toFile()
                    );


                if (buffered == null) {

                    throw new IllegalStateException(
                        "Unreadable image: "
                        + imagePath
                    );
                }


                int width =
                    buffered.getWidth();

                int height =
                    buffered.getHeight();


                for (GroundTruth gt :
                        record.objects) {

                    gt.matched = false;

                    gtCount[
                        gt.classId
                    ]++;
                }


                Image image =
                    ImageFactory
                        .getInstance()
                        .fromFile(imagePath);


                long start =
                    System.nanoTime();


                DetectedObjects result =
                    predictor.predict(image);


                totalInferenceNanos +=
                    System.nanoTime()
                    - start;


                List<DetectedObjects.DetectedObject>
                    detections =
                        new ArrayList<>(
                            result.items()
                        );


                detections.sort(
                    Comparator.comparingDouble(
                        (DetectedObjects.DetectedObject d) ->
                            d.getProbability()
                    ).reversed()
                );


                for (DetectedObjects.DetectedObject detection :
                        detections) {

                    int predictedClass =
                        classId(
                            detection.getClassName()
                        );


                    if (predictedClass < 0) {
                        continue;
                    }


                    BoundingBox box =
                        detection
                            .getBoundingBox();


                    if (!(box instanceof Mask)) {
                        continue;
                    }


                    Mask predictedMaskObject =
                        (Mask) box;


                    boolean[] predicted =
                        predictedMask(
                            predictedMaskObject,
                            box.getBounds(),
                            width,
                            height
                        );


                    GroundTruth bestGt = null;

                    MaskScore bestScore = null;


                    for (GroundTruth gt :
                            record.objects) {

                        if (gt.matched
                                || gt.classId
                                    != predictedClass) {

                            continue;
                        }


                        boolean[] truth =
                            groundTruthMask(
                                gt,
                                width,
                                height
                            );


                        MaskScore score =
                            compareMasks(
                                predicted,
                                truth
                            );


                        if (bestScore == null
                                || score.iou
                                    > bestScore.iou) {

                            bestScore =
                                score;

                            bestGt =
                                gt;
                        }
                    }


                    if (bestGt != null
                            && bestScore != null
                            && bestScore.iou > 0.0) {

                        bestGt.matched =
                            true;


                        iouSum[
                            predictedClass
                        ] += bestScore.iou;


                        diceSum[
                            predictedClass
                        ] += bestScore.dice;


                        matchedCount[
                            predictedClass
                        ]++;
                    }
                }


                evaluated++;


                if (evaluated % 25 == 0
                        || evaluated
                            == images.size()) {

                    System.out.println(
                        "Evaluated "
                        + evaluated
                        + " / "
                        + images.size()
                    );
                }
            }
        }


        System.out.println();
        System.out.println(
            "===== FINAL FOLD-4 MASK RESULTS ====="
        );


        System.out.printf(
            "%-18s %8s %10s %10s%n",
            "Class",
            "Matched",
            "Mean IoU",
            "Mean Dice"
        );


        double overallIouSum = 0.0;
        double overallDiceSum = 0.0;

        int overallGt = 0;


        StringBuilder csv =
            new StringBuilder();

        csv.append(
            "class,gt,matched,mean_iou,mean_dice\n"
        );


        for (int c = 0;
             c < CLASSES.length;
             c++) {

            /*
             * Unmatched GT objects contribute zero.
             * Therefore divide by total GT count,
             * not only matched predictions.
             */
            double meanIou =
                gtCount[c] == 0
                ? 0.0
                : iouSum[c]
                  / gtCount[c];


            double meanDice =
                gtCount[c] == 0
                ? 0.0
                : diceSum[c]
                  / gtCount[c];


            overallIouSum +=
                iouSum[c];

            overallDiceSum +=
                diceSum[c];

            overallGt +=
                gtCount[c];


            System.out.printf(
                Locale.US,
                "%-18s %8d %10.4f %10.4f%n",
                CLASSES[c],
                matchedCount[c],
                meanIou,
                meanDice
            );


            csv.append(
                String.format(
                    Locale.US,
                    "%s,%d,%d,%.6f,%.6f%n",
                    CLASSES[c],
                    gtCount[c],
                    matchedCount[c],
                    meanIou,
                    meanDice
                )
            );
        }


        double meanIou =
            overallGt == 0
            ? 0.0
            : overallIouSum
              / overallGt;


        double meanDice =
            overallGt == 0
            ? 0.0
            : overallDiceSum
              / overallGt;


        double averageMs =
            totalInferenceNanos
            / 1_000_000.0
            / images.size();


        double fps =
            averageMs <= 0.0
            ? 0.0
            : 1000.0 / averageMs;


        System.out.println();


        System.out.printf(
            Locale.US,
            "Mean mask IoU       : %.4f%n",
            meanIou
        );


        System.out.printf(
            Locale.US,
            "Mean Dice           : %.4f%n",
            meanDice
        );


        System.out.printf(
            Locale.US,
            "Average inference   : %.2f ms/image%n",
            averageMs
        );


        System.out.printf(
            Locale.US,
            "Approx Java FPS     : %.2f%n",
            fps
        );


        Files.createDirectories(
            RESULTS
        );


        csv.append(
            String.format(
                Locale.US,
                "OVERALL,%d,,%.6f,%.6f%n",
                overallGt,
                meanIou,
                meanDice
            )
        );


        Path resultFile =
            RESULTS.resolve(
                "segmentation_final_fold4.csv"
            );


        Files.writeString(
            resultFile,
            csv.toString()
        );


        System.out.println(
            "Results saved: "
            + resultFile
        );


        System.out.println();

        System.out.println(
            "Fold 4 used exactly for final "
            + "frozen segmentation evaluation."
        );


        System.out.println(
            "SEGMENTATION FINAL EVALUATION: PASS"
        );
    }
}
