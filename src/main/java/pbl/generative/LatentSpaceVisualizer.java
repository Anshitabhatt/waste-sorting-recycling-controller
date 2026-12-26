package pbl.generative;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import javax.imageio.ImageIO;

public final class LatentSpaceVisualizer {

    private static final Path CSV =
        Paths.get(
            "results/metrics/vae_latent_space.csv"
        );

    private static final Path OUTPUT =
        Paths.get(
            "results/metrics/vae_latent_space.png"
        );

    private static final int WIDTH = 1000;
    private static final int HEIGHT = 750;

    private static final int LEFT = 90;
    private static final int RIGHT = 50;
    private static final int TOP = 90;
    private static final int BOTTOM = 90;


    private static final class Point {

        final double x;
        final double y;
        final String material;

        Point(
                double x,
                double y,
                String material) {

            this.x = x;
            this.y = y;
            this.material = material;
        }
    }


    private LatentSpaceVisualizer() {
    }


    private static Color colorFor(
            String material) {

        switch (material) {

            case "METAL":
                return new Color(
                    31,
                    119,
                    180,
                    175
                );

            case "GLASS":
                return new Color(
                    44,
                    160,
                    44,
                    175
                );

            case "PAPER_CARDBOARD":
                return new Color(
                    255,
                    127,
                    14,
                    175
                );

            default:
                return Color.GRAY;
        }
    }


    private static int mapX(
            double value,
            double min,
            double max) {

        double normalized =
            (value - min)
            / (max - min);

        return LEFT
            + (int) Math.round(
                normalized
                * (WIDTH - LEFT - RIGHT)
            );
    }


    private static int mapY(
            double value,
            double min,
            double max) {

        double normalized =
            (value - min)
            / (max - min);

        return HEIGHT
            - BOTTOM
            - (int) Math.round(
                normalized
                * (HEIGHT - TOP - BOTTOM)
            );
    }


    public static void main(String[] args)
            throws Exception {

        if (!Files.exists(CSV)) {

            throw new IllegalStateException(
                "Latent CSV missing: "
                + CSV
            );
        }


        List<Point> points =
            new ArrayList<>();


        try (BufferedReader reader =
                Files.newBufferedReader(CSV)) {

            String header =
                reader.readLine();


            if (header == null) {

                throw new IllegalStateException(
                    "Latent CSV is empty."
                );
            }


            String line;


            while ((line =
                    reader.readLine()) != null) {

                if (line.isBlank()) {
                    continue;
                }


                String[] p =
                    line.split(
                        ",",
                        5
                    );


                if (p.length < 3) {

                    throw new IllegalStateException(
                        "Invalid latent CSV row."
                    );
                }


                points.add(
                    new Point(
                        Double.parseDouble(
                            p[0]
                        ),
                        Double.parseDouble(
                            p[1]
                        ),
                        p[2]
                    )
                );
            }
        }


        if (points.size() != 980) {

            throw new IllegalStateException(
                "Expected 980 latent points, got "
                + points.size()
            );
        }


        double minX =
            Double.POSITIVE_INFINITY;

        double maxX =
            Double.NEGATIVE_INFINITY;

        double minY =
            Double.POSITIVE_INFINITY;

        double maxY =
            Double.NEGATIVE_INFINITY;


        for (Point point :
                points) {

            minX =
                Math.min(
                    minX,
                    point.x
                );

            maxX =
                Math.max(
                    maxX,
                    point.x
                );

            minY =
                Math.min(
                    minY,
                    point.y
                );

            maxY =
                Math.max(
                    maxY,
                    point.y
                );
        }


        /*
         * Small margin around the latent space.
         */
        double xPadding =
            Math.max(
                0.1,
                (maxX - minX)
                * 0.05
            );

        double yPadding =
            Math.max(
                0.1,
                (maxY - minY)
                * 0.05
            );


        minX -= xPadding;
        maxX += xPadding;

        minY -= yPadding;
        maxY += yPadding;


        BufferedImage image =
            new BufferedImage(
                WIDTH,
                HEIGHT,
                BufferedImage.TYPE_INT_RGB
            );


        Graphics2D g =
            image.createGraphics();


        g.setRenderingHint(
            RenderingHints.KEY_ANTIALIASING,
            RenderingHints.VALUE_ANTIALIAS_ON
        );


        g.setColor(
            Color.WHITE
        );

        g.fillRect(
            0,
            0,
            WIDTH,
            HEIGHT
        );


        g.setColor(
            new Color(
                245,
                245,
                245
            )
        );

        g.fillRect(
            LEFT,
            TOP,
            WIDTH - LEFT - RIGHT,
            HEIGHT - TOP - BOTTOM
        );


        /*
         * Grid.
         */
        g.setStroke(
            new BasicStroke(
                1.0f
            )
        );

        g.setColor(
            new Color(
                215,
                215,
                215
            )
        );


        for (int i = 0;
             i <= 10;
             i++) {

            int x =
                LEFT
                + i
                * (WIDTH - LEFT - RIGHT)
                / 10;

            int y =
                TOP
                + i
                * (HEIGHT - TOP - BOTTOM)
                / 10;


            g.drawLine(
                x,
                TOP,
                x,
                HEIGHT - BOTTOM
            );


            g.drawLine(
                LEFT,
                y,
                WIDTH - RIGHT,
                y
            );
        }


        /*
         * Axes.
         */
        g.setColor(
            Color.DARK_GRAY
        );

        g.setStroke(
            new BasicStroke(
                2.0f
            )
        );


        g.drawLine(
            LEFT,
            HEIGHT - BOTTOM,
            WIDTH - RIGHT,
            HEIGHT - BOTTOM
        );


        g.drawLine(
            LEFT,
            TOP,
            LEFT,
            HEIGHT - BOTTOM
        );


        /*
         * Points.
         */
        for (Point point :
                points) {

            int x =
                mapX(
                    point.x,
                    minX,
                    maxX
                );

            int y =
                mapY(
                    point.y,
                    minY,
                    maxY
                );


            g.setColor(
                colorFor(
                    point.material
                )
            );


            g.fillOval(
                x - 4,
                y - 4,
                8,
                8
            );
        }


        /*
         * Title.
         */
        g.setColor(
            Color.BLACK
        );

        g.setFont(
            new Font(
                "SansSerif",
                Font.BOLD,
                24
            )
        );


        g.drawString(
            "VAE Latent Space — Rare Waste Categories",
            LEFT,
            45
        );


        g.setFont(
            new Font(
                "SansSerif",
                Font.PLAIN,
                15
            )
        );


        g.drawString(
            "2D posterior means from 980 development samples",
            LEFT,
            70
        );


        /*
         * Axis labels.
         */
        g.setFont(
            new Font(
                "SansSerif",
                Font.BOLD,
                16
            )
        );


        g.drawString(
            "Latent dimension 1",
            WIDTH / 2 - 70,
            HEIGHT - 30
        );


        g.rotate(
            -Math.PI / 2
        );


        g.drawString(
            "Latent dimension 2",
            -HEIGHT / 2 - 70,
            30
        );


        g.rotate(
            Math.PI / 2
        );


        /*
         * Legend.
         */
        String[] classes = {
            "METAL",
            "GLASS",
            "PAPER_CARDBOARD"
        };


        int legendX =
            WIDTH - 250;

        int legendY =
            110;


        g.setFont(
            new Font(
                "SansSerif",
                Font.PLAIN,
                14
            )
        );


        for (int i = 0;
             i < classes.length;
             i++) {

            int y =
                legendY
                + i * 28;


            g.setColor(
                colorFor(
                    classes[i]
                )
            );


            g.fillOval(
                legendX,
                y - 9,
                12,
                12
            );


            g.setColor(
                Color.BLACK
            );


            g.drawString(
                classes[i],
                legendX + 20,
                y + 1
            );
        }


        g.dispose();


        Files.createDirectories(
            OUTPUT.getParent()
        );


        ImageIO.write(
            image,
            "png",
            OUTPUT.toFile()
        );


        System.out.println(
            "======================================"
        );

        System.out.println(
            " VAE LATENT VISUALIZATION — JAVA"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Latent points : "
            + points.size()
        );

        System.out.println(
            "Classes       : 3"
        );

        System.out.println(
            "Output        : "
            + OUTPUT
        );

        System.out.println();
        System.out.println(
            "LATENT SPACE VISUALIZATION: PASS"
        );
    }
}
