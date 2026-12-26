package pbl.generative;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import javax.imageio.ImageIO;

public final class GenerativeDataset {

    public static final int IMAGE_SIZE = 32;

    public static final int FEATURES =
        IMAGE_SIZE * IMAGE_SIZE;

    private static final Path CLASSIFICATION_ROOT =
        Paths.get(
            "data/model_data/classification"
        );

    private static final List<String> RARE_CLASSES =
        List.of(
            "METAL",
            "GLASS",
            "PAPER_CARDBOARD"
        );


    public static final class Sample {

        public final float[] pixels;
        public final String material;
        public final int fold;
        public final String fileName;

        Sample(
                float[] pixels,
                String material,
                int fold,
                String fileName) {

            this.pixels = pixels;
            this.material = material;
            this.fold = fold;
            this.fileName = fileName;
        }
    }


    private GenerativeDataset() {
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


    private static float[] loadImage(
            Path path)
            throws Exception {

        BufferedImage original =
            ImageIO.read(
                path.toFile()
            );


        if (original == null) {

            throw new IllegalStateException(
                "Unreadable image: "
                + path
            );
        }


        BufferedImage resized =
            new BufferedImage(
                IMAGE_SIZE,
                IMAGE_SIZE,
                BufferedImage.TYPE_BYTE_GRAY
            );


        Graphics2D graphics =
            resized.createGraphics();


        graphics.setRenderingHint(
            RenderingHints.KEY_INTERPOLATION,
            RenderingHints
                .VALUE_INTERPOLATION_BILINEAR
        );


        graphics.drawImage(
            original,
            0,
            0,
            IMAGE_SIZE,
            IMAGE_SIZE,
            null
        );


        graphics.dispose();


        float[] pixels =
            new float[FEATURES];


        int index = 0;


        for (int y = 0;
             y < IMAGE_SIZE;
             y++) {

            for (int x = 0;
                 x < IMAGE_SIZE;
                 x++) {

                int gray =
                    resized.getRaster()
                        .getSample(
                            x,
                            y,
                            0
                        );


                pixels[index++] =
                    gray / 255.0f;
            }
        }


        return pixels;
    }


    public static List<Sample> loadDevelopment()
            throws Exception {

        if (!Files.exists(
                CLASSIFICATION_ROOT)) {

            throw new IllegalStateException(
                "Classification root missing: "
                + CLASSIFICATION_ROOT
            );
        }


        List<Sample> samples =
            new ArrayList<>();


        /*
         * Development only:
         *
         * folds 0,1,2 = original training folds
         * fold 3      = development/validation
         * fold 4      = FINAL TEST, never loaded here
         */
        for (int fold = 0;
             fold <= 3;
             fold++) {

            Path foldRoot =
                CLASSIFICATION_ROOT.resolve(
                    "fold" + fold
                );


            if (!Files.exists(foldRoot)) {

                throw new IllegalStateException(
                    "Missing classification fold: "
                    + foldRoot
                );
            }


            for (String material :
                    RARE_CLASSES) {

                Path classRoot =
                    foldRoot.resolve(
                        material
                    );


                if (!Files.exists(classRoot)) {

                    throw new IllegalStateException(
                        "Missing class directory: "
                        + classRoot
                    );
                }


                try (var stream =
                        Files.list(classRoot)) {

                    List<Path> imageFiles =
                        stream
                            .filter(
                                Files::isRegularFile
                            )
                            .filter(
                                path -> {

                                    String name =
                                        path.getFileName()
                                            .toString()
                                            .toLowerCase();

                                    return name.endsWith(".jpg")
                                        || name.endsWith(".jpeg")
                                        || name.endsWith(".png");
                                }
                            )
                            .sorted()
                            .toList();


                    for (Path imagePath :
                            imageFiles) {

                        samples.add(
                            new Sample(
                                loadImage(
                                    imagePath
                                ),
                                material,
                                fold,
                                imagePath
                                    .toString()
                            )
                        );
                    }
                }
            }
        }


        Collections.shuffle(
            samples,
            new Random(
                20261122L
            )
        );


        return samples;
    }

    public static void main(String[] args)
            throws Exception {

        List<Sample> samples =
            loadDevelopment();


        if (samples.isEmpty()) {

            throw new IllegalStateException(
                "No rare-class generative samples."
            );
        }


        int metal = 0;
        int glass = 0;
        int paper = 0;
        int fold4 = 0;


        for (Sample sample :
                samples) {

            switch (sample.material) {

                case "METAL":
                    metal++;
                    break;

                case "GLASS":
                    glass++;
                    break;

                case "PAPER_CARDBOARD":
                    paper++;
                    break;

                default:
                    throw new IllegalStateException(
                        "Unexpected material: "
                        + sample.material
                    );
            }


            if (sample.fold == 4) {
                fold4++;
            }


            if (sample.pixels.length
                    != FEATURES) {

                throw new IllegalStateException(
                    "Image vector size failed."
                );
            }
        }


        Collections.shuffle(
            samples,
            new Random(
                20261122L
            )
        );


        System.out.println(
            "======================================"
        );

        System.out.println(
            " GENERATIVE DATASET — JAVA"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Representation : 32 x 32 grayscale"
        );

        System.out.println(
            "Features/image : "
            + FEATURES
        );

        System.out.println(
            "Classes        : METAL, GLASS, "
            + "PAPER_CARDBOARD"
        );

        System.out.println(
            "Metal samples  : "
            + metal
        );

        System.out.println(
            "Glass samples  : "
            + glass
        );

        System.out.println(
            "Paper samples  : "
            + paper
        );

        System.out.println(
            "Total samples  : "
            + samples.size()
        );

        System.out.println(
            "Fold-4 samples : "
            + fold4
        );


        if (fold4 != 0) {

            throw new IllegalStateException(
                "Fold 4 entered generative development."
            );
        }


        System.out.println();
        System.out.println(
            "GENERATIVE DATASET: PASS"
        );
    }
}
