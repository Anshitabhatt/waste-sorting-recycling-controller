package pbl.segmentation;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import javax.imageio.ImageIO;

public final class SegmentationDatasetExporter {

    private static final Path CSV =
        Paths.get(
            "data/model_data/segmentation/annotations.csv"
        );

    private static final Path IMAGE_ROOT =
        Paths.get(
            "data/prepared/images"
        );

    private static final Path OUTPUT =
        Paths.get(
            "data/yolo-seg-waste"
        );

    private static final String[] CLASSES = {
        "PLASTIC",
        "METAL",
        "GLASS",
        "PAPER_CARDBOARD",
        "NON_TARGET"
    };

    private static final ObjectMapper JSON =
        new ObjectMapper();


    private static final class Annotation {

        final int classId;
        final String segmentation;

        Annotation(
                int classId,
                String segmentation) {

            this.classId = classId;
            this.segmentation = segmentation;
        }
    }


    private static final class ImageEntry {

        final int imageId;
        final String fileName;
        final int fold;

        final List<Annotation> annotations =
            new ArrayList<>();

        ImageEntry(
                int imageId,
                String fileName,
                int fold) {

            this.imageId = imageId;
            this.fileName = fileName;
            this.fold = fold;
        }
    }


    private SegmentationDatasetExporter() {
    }


    /*
     * The segmentation field itself contains commas,
     * so String.split(",") must NOT be used here.
     *
     * This parser handles normal CSV quoted fields
     * and escaped quotes.
     */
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
            String material) {

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            if (CLASSES[i]
                    .equals(material)) {

                return i;
            }
        }

        throw new IllegalArgumentException(
            "Unknown material: " + material
        );
    }


    private static String uniqueImageName(
            ImageEntry image) {

        String original =
            Paths.get(image.fileName)
                .getFileName()
                .toString();

        return String.format(
            "%06d_%s",
            image.imageId,
            original
        );
    }


    private static String labelName(
            ImageEntry image) {

        String name =
            uniqueImageName(image);

        int dot =
            name.lastIndexOf('.');

        if (dot > 0) {
            name =
                name.substring(
                    0,
                    dot
                );
        }

        return name + ".txt";
    }


    private static String polygonLine(
            int classId,
            JsonNode polygon,
            double imageWidth,
            double imageHeight) {

        if (!polygon.isArray()
                || polygon.size() < 6
                || polygon.size() % 2 != 0) {

            throw new IllegalStateException(
                "Invalid polygon structure."
            );
        }


        StringBuilder line =
            new StringBuilder();

        line.append(classId);


        for (int i = 0;
             i < polygon.size();
             i += 2) {

            double x =
                polygon.get(i)
                    .asDouble();

            double y =
                polygon.get(i + 1)
                    .asDouble();


            double nx =
                x / imageWidth;

            double ny =
                y / imageHeight;


            /*
             * The Java TACO pipeline already validated
             * these coordinates. This is a final guard.
             */
            if (nx < 0.0
                    || nx > 1.0
                    || ny < 0.0
                    || ny > 1.0) {

                throw new IllegalStateException(
                    "Polygon coordinate outside [0,1]."
                );
            }


            line.append(
                String.format(
                    Locale.US,
                    " %.8f %.8f",
                    nx,
                    ny
                )
            );
        }


        line.append(
            System.lineSeparator()
        );

        return line.toString();
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " YOLO SEGMENTATION DATASET — JAVA"
        );

        System.out.println(
            "======================================"
        );


        if (!Files.exists(CSV)) {

            throw new IllegalStateException(
                "Segmentation CSV missing: "
                + CSV
            );
        }


        Map<Integer, ImageEntry> images =
            new LinkedHashMap<>();


        try (BufferedReader reader =
                Files.newBufferedReader(CSV)) {

            String header =
                reader.readLine();

            if (header == null
                    || !header.contains(
                        "segmentation"
                    )) {

                throw new IllegalStateException(
                    "Unexpected segmentation CSV."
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
                        "Unexpected segmentation row: "
                        + p.size()
                        + " columns"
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

                String material =
                    p.get(4);

                String segmentation =
                    p.get(5);


                /*
                 * Fold 4 remains completely outside
                 * segmentation development.
                 */
                if (fold == 4) {
                    continue;
                }


                if (fold < 0
                        || fold > 3) {

                    throw new IllegalStateException(
                        "Unexpected fold: "
                        + fold
                    );
                }


                ImageEntry image =
                    images.computeIfAbsent(
                        imageId,
                        id ->
                            new ImageEntry(
                                id,
                                fileName,
                                fold
                            )
                    );


                if (image.fold != fold) {

                    throw new IllegalStateException(
                        "Image assigned to multiple folds: "
                        + imageId
                    );
                }


                image.annotations.add(
                    new Annotation(
                        classId(material),
                        segmentation
                    )
                );
            }
        }


        Path trainImages =
            OUTPUT.resolve(
                "images/train"
            );

        Path valImages =
            OUTPUT.resolve(
                "images/val"
            );

        Path trainLabels =
            OUTPUT.resolve(
                "labels/train"
            );

        Path valLabels =
            OUTPUT.resolve(
                "labels/val"
            );


        Files.createDirectories(
            trainImages
        );

        Files.createDirectories(
            valImages
        );

        Files.createDirectories(
            trainLabels
        );

        Files.createDirectories(
            valLabels
        );


        int trainImageCount = 0;
        int valImageCount = 0;

        int trainObjectCount = 0;
        int valObjectCount = 0;

        int trainPolygonCount = 0;
        int valPolygonCount = 0;


        for (ImageEntry image :
                images.values()) {

            Path source =
                IMAGE_ROOT.resolve(
                    image.fileName
                );


            BufferedImage buffered =
                ImageIO.read(
                    source.toFile()
                );


            if (buffered == null) {

                throw new IllegalStateException(
                    "Unreadable image: "
                    + source
                );
            }


            double width =
                buffered.getWidth();

            double height =
                buffered.getHeight();


            Path imageDestination;
            Path labelDestination;


            if (image.fold <= 2) {

                imageDestination =
                    trainImages;

                labelDestination =
                    trainLabels;

                trainImageCount++;
                trainObjectCount +=
                    image.annotations.size();

            } else if (image.fold == 3) {

                imageDestination =
                    valImages;

                labelDestination =
                    valLabels;

                valImageCount++;
                valObjectCount +=
                    image.annotations.size();

            } else {

                throw new IllegalStateException(
                    "Fold 4 entered segmentation export."
                );
            }


            Files.copy(
                source,
                imageDestination.resolve(
                    uniqueImageName(image)
                ),
                StandardCopyOption
                    .REPLACE_EXISTING
            );


            StringBuilder labels =
                new StringBuilder();


            for (Annotation annotation :
                    image.annotations) {

                JsonNode segmentation =
                    JSON.readTree(
                        annotation.segmentation
                    );


                if (!segmentation.isArray()
                        || segmentation.isEmpty()) {

                    throw new IllegalStateException(
                        "Invalid segmentation for image "
                        + image.imageId
                    );
                }


                /*
                 * COCO allows multiple polygons for
                 * one object. YOLO segmentation uses
                 * one polygon per label line.
                 *
                 * Preserve every valid polygon.
                 */
                for (JsonNode polygon :
                        segmentation) {

                    labels.append(
                        polygonLine(
                            annotation.classId,
                            polygon,
                            width,
                            height
                        )
                    );


                    if (image.fold <= 2) {
                        trainPolygonCount++;
                    } else {
                        valPolygonCount++;
                    }
                }
            }


            Files.writeString(
                labelDestination.resolve(
                    labelName(image)
                ),
                labels.toString()
            );
        }


        String yaml =
            "path: "
            + OUTPUT.toAbsolutePath()
            + System.lineSeparator()
            + "train: images/train"
            + System.lineSeparator()
            + "val: images/val"
            + System.lineSeparator()
            + System.lineSeparator()
            + "names:"
            + System.lineSeparator()
            + "  0: PLASTIC"
            + System.lineSeparator()
            + "  1: METAL"
            + System.lineSeparator()
            + "  2: GLASS"
            + System.lineSeparator()
            + "  3: PAPER_CARDBOARD"
            + System.lineSeparator()
            + "  4: NON_TARGET"
            + System.lineSeparator();


        Files.writeString(
            OUTPUT.resolve(
                "dataset.yaml"
            ),
            yaml
        );


        System.out.println(
            "Training images    : "
            + trainImageCount
        );

        System.out.println(
            "Training objects   : "
            + trainObjectCount
        );

        System.out.println(
            "Training polygons  : "
            + trainPolygonCount
        );

        System.out.println(
            "Validation images  : "
            + valImageCount
        );

        System.out.println(
            "Validation objects : "
            + valObjectCount
        );

        System.out.println(
            "Validation polygons: "
            + valPolygonCount
        );

        System.out.println(
            "Fold-4 exported    : 0"
        );


        /*
         * Object counts must remain identical to
         * detection development splits.
         */
        if (trainImageCount != 900
                || trainObjectCount != 2880
                || valImageCount != 300
                || valObjectCount != 939) {

            throw new IllegalStateException(
                "Segmentation split counts changed."
            );
        }


        if (trainPolygonCount
                    < trainObjectCount
                || valPolygonCount
                    < valObjectCount) {

            throw new IllegalStateException(
                "Polygon count cannot be smaller "
                + "than object count."
            );
        }


        System.out.println();
        System.out.println(
            "Classes:"
        );

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            System.out.println(
                i + " = " + CLASSES[i]
            );
        }


        System.out.println();
        System.out.println(
            "YOLO SEGMENTATION DATASET: PASS"
        );

        System.out.println(
            "Output: "
            + OUTPUT
        );
    }
}
