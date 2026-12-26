package pbl.application;

import java.io.File;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import ai.djl.inference.Predictor;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.BoundingBox;
import ai.djl.modality.cv.output.Rectangle;
import ai.djl.repository.zoo.ZooModel;

import javafx.application.Platform;
import javafx.concurrent.Task;

import pbl.detection.YoloDetector;
import pbl.quality.ContaminationAnalyzer;

import javafx.application.Application;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.StackPane;
import javafx.scene.layout.VBox;
import javafx.stage.FileChooser;
import javafx.stage.Stage;

public class WasteGui extends Application {

    private File selectedImage;

    private static final Path ANALYSIS_PREVIEW =
        Paths.get(
            "results/gui/analysis-preview.png"
        );

    private final ImageView inputImage = new ImageView();
    private final ImageView analyzedImage = new ImageView();

    private final Label inputPlaceholder =
        new Label("Select an image to begin");

    private final Label analysisPlaceholder =
        new Label("Analysis preview will appear here");

    private final Label fileLabel =
        new Label("No image selected");

    private final Label plasticValue = valueLabel();
    private final Label metalValue = valueLabel();
    private final Label glassValue = valueLabel();
    private final Label paperValue = valueLabel();
    private final Label nonTargetValue = valueLabel();

    private final Label purityValue = valueLabel();
    private final Label contaminationValue = valueLabel();
    private final Label processingValue = valueLabel();

    private final Label decisionValue =
        new Label("Awaiting analysis");

    private final Label statusLabel =
        new Label("System ready");

    @Override
    public void start(Stage stage) {

        BorderPane root = new BorderPane();

        root.setStyle(
            "-fx-background-color: #F5F7F6;"
        );

        root.setTop(createHeader());
        root.setCenter(createDashboard(stage));
        root.setBottom(createStatusBar());

        Scene scene = new Scene(root, 1180, 700);

        stage.setTitle(
            "Waste Sorting & Recycling Quality Controller"
        );

        stage.setScene(scene);
        stage.setMinWidth(1050);
        stage.setMinHeight(650);
        stage.show();
    }

    private HBox createHeader() {

        Label brand = new Label("WASTE INTELLIGENCE");

        brand.setStyle(
            "-fx-font-size: 28px;" +
            "-fx-font-weight: 700;" +
            "-fx-text-fill: #173F35;"
        );

        Label subtitle =
            new Label("Recycling Quality Controller");

        subtitle.setStyle(
            "-fx-font-size: 14px;" +
            "-fx-text-fill: #62766F;"
        );

        VBox left =
            new VBox(6, brand, subtitle);

        Label name = new Label("Anshita Bhatt");

        name.setStyle(
            "-fx-font-size: 15px;" +
            "-fx-font-weight: bold;" +
            "-fx-text-fill: #173F35;"
        );

        Label project =
            new Label("Deep Learning PBL");

        project.setStyle(
            "-fx-font-size: 12px;" +
            "-fx-text-fill: #71827D;"
        );

        VBox right =
            new VBox(4, name, project);

        right.setAlignment(Pos.CENTER_RIGHT);

        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);

        HBox header =
            new HBox(20, left, spacer, right);

        header.setAlignment(Pos.CENTER_LEFT);

        header.setPadding(
            new Insets(24, 36, 22, 36)
        );

        header.setStyle(
            "-fx-background-color: white;" +
            "-fx-border-color: #E1E8E5;" +
            "-fx-border-width: 0 0 1 0;"
        );

        return header;
    }

    private VBox createDashboard(Stage stage) {

        Label heading = new Label("Waste Analysis");

        heading.setStyle(
            "-fx-font-size: 21px;" +
            "-fx-font-weight: 600;" +
            "-fx-text-fill: #203E36;"
        );

        Label description = new Label(
            "Analyze a waste image to identify materials " +
            "and evaluate recycling quality."
        );

        description.setStyle(
            "-fx-font-size: 13px;" +
            "-fx-text-fill: #70817C;"
        );

        VBox intro =
            new VBox(4, heading, description);

        VBox inputCard =
            createInputCard(stage);

        VBox previewCard =
            createPreviewCard();

        VBox resultsCard =
            createResultsCard();

        HBox cards =
            new HBox(
                18,
                inputCard,
                previewCard,
                resultsCard
            );

        cards.setAlignment(Pos.TOP_CENTER);

        HBox.setHgrow(inputCard, Priority.ALWAYS);
        HBox.setHgrow(previewCard, Priority.ALWAYS);

        VBox dashboard =
            new VBox(20, intro, cards);

        dashboard.setPadding(
            new Insets(24, 36, 24, 36)
        );

        return dashboard;
    }

    private VBox createInputCard(Stage stage) {

        Label title = cardTitle("INPUT IMAGE");

        configureImageView(inputImage);

        StackPane imageArea =
            createImageArea(
                inputImage,
                inputPlaceholder
            );

        Button selectButton =
            new Button("Choose Image");

        selectButton.setStyle(primaryButton());

        selectButton.setMaxWidth(Double.MAX_VALUE);

        selectButton.setOnAction(
            event -> chooseImage(stage)
        );

        fileLabel.setStyle(
            "-fx-font-size: 12px;" +
            "-fx-text-fill: #74837F;"
        );

        VBox card = new VBox(
            14,
            title,
            imageArea,
            selectButton,
            fileLabel
        );

        styleCard(card);

        card.setPrefWidth(350);

        return card;
    }

    private VBox createPreviewCard() {

        Label title =
            cardTitle("ANALYSIS PREVIEW");

        configureImageView(analyzedImage);

        StackPane imageArea =
            createImageArea(
                analyzedImage,
                analysisPlaceholder
            );

        Button analyzeButton =
            new Button("Analyze Waste");

        analyzeButton.setStyle(primaryButton());

        analyzeButton.setMaxWidth(Double.MAX_VALUE);

        analyzeButton.setOnAction(
            event -> analyzeImage()
        );

        Label note = new Label(
            "Detection and segmentation results " +
            "will be displayed here."
        );

        note.setWrapText(true);

        note.setStyle(
            "-fx-font-size: 12px;" +
            "-fx-text-fill: #74837F;"
        );

        VBox card = new VBox(
            14,
            title,
            imageArea,
            analyzeButton,
            note
        );

        styleCard(card);

        card.setPrefWidth(350);

        return card;
    }

    private VBox createResultsCard() {

        Label title = cardTitle("RESULTS");

        Label composition =
            smallHeading("Material Composition");

        VBox materials = new VBox(
            14,
            resultRow("Plastic", plasticValue),
            resultRow("Metal", metalValue),
            resultRow("Glass", glassValue),
            resultRow(
                "Paper / Cardboard",
                paperValue
            ),
            resultRow(
                "Non-Target",
                nonTargetValue
            )
        );

        Label quality =
            smallHeading("Quality Assessment");

        VBox qualityRows = new VBox(
            14,
            resultRow("Purity", purityValue),
            resultRow(
                "Contamination",
                contaminationValue
            ),
            resultRow(
                "Processing Time",
                processingValue
            )
        );

        Label decisionHeading =
            smallHeading("Recycling Decision");

        decisionValue.setWrapText(true);

        decisionValue.setStyle(
            "-fx-font-size: 17px;" +
            "-fx-font-weight: 600;" +
            "-fx-text-fill: #1F6655;"
        );

        VBox card = new VBox(
            19,
            title,
            composition,
            materials,
            divider(),
            quality,
            qualityRows,
            divider(),
            decisionHeading,
            decisionValue
        );

        styleCard(card);

        card.setPrefWidth(310);
        card.setMinWidth(290);

        return card;
    }

    private StackPane createImageArea(
            ImageView imageView,
            Label placeholder) {

        placeholder.setStyle(
            "-fx-font-size: 13px;" +
            "-fx-text-fill: #98A6A1;"
        );

        StackPane area =
            new StackPane(placeholder, imageView);

        area.setPrefHeight(300);
        area.setMinHeight(300);

        area.setStyle(
            "-fx-background-color: #F8FAF9;" +
            "-fx-background-radius: 10;" +
            "-fx-border-color: #DDE6E2;" +
            "-fx-border-radius: 10;"
        );

        return area;
    }

    private void chooseImage(Stage stage) {

        FileChooser chooser =
            new FileChooser();

        chooser.setTitle("Select Waste Image");

        chooser.getExtensionFilters().add(
            new FileChooser.ExtensionFilter(
                "Image Files",
                "*.jpg",
                "*.jpeg",
                "*.png"
            )
        );

        File file =
            chooser.showOpenDialog(stage);

        if (file == null) {
            return;
        }

        selectedImage = file;

        Image image =
            new Image(file.toURI().toString());

        inputImage.setImage(image);
        inputPlaceholder.setVisible(false);

        analyzedImage.setImage(null);
        analysisPlaceholder.setVisible(true);

        fileLabel.setText(file.getName());

        clearResults();

        statusLabel.setText(
            "Image loaded — ready for analysis"
        );
    }

    private void analyzeImage() {

        if (selectedImage == null) {

            statusLabel.setText(
                "Please choose an image first"
            );

            return;
        }


        clearResults();

        decisionValue.setText(
            "Analyzing..."
        );

        statusLabel.setText(
            "Running frozen YOLO waste model..."
        );


        /*
         * Model inference runs outside the JavaFX
         * application thread so the GUI remains
         * responsive.
         */
        Task<AnalysisResult> task =
            new Task<>() {

                @Override
                protected AnalysisResult call()
                        throws Exception {

                    long start =
                        System.nanoTime();


                    try (ZooModel<
                                ai.djl.modality.cv.Image,
                                DetectedObjects> model =
                                YoloDetector
                                    .createCriteria()
                                    .loadModel();

                         Predictor<
                                ai.djl.modality.cv.Image,
                                DetectedObjects> predictor =
                                model.newPredictor()) {


                        ai.djl.modality.cv.Image image =
                            ImageFactory
                                .getInstance()
                                .fromFile(
                                    selectedImage
                                        .toPath()
                                );


                        DetectedObjects detections =
                            predictor.predict(
                                image
                            );


                        /*
                         * Create a separate annotated copy.
                         * The original selected image is
                         * never modified.
                         */
                        /*
                         * Draw predictions ourselves because
                         * the TorchScript translator returns
                         * coordinates relative to its 640x640
                         * inference input.
                         */
                        BufferedImage preview =
                            ImageIO.read(
                                selectedImage
                                    .toPath()
                                    .toFile()
                            );


                        Graphics2D graphics =
                            preview.createGraphics();


                        graphics.setStroke(
                            new BasicStroke(4.0f)
                        );

                        graphics.setFont(
                            new Font(
                                "SansSerif",
                                Font.BOLD,
                                20
                            )
                        );


                        for (ai.djl.modality.Classifications.Classification item :
                                detections.items()) {

                            DetectedObjects.DetectedObject detection =
                                (DetectedObjects.DetectedObject) item;

                            BoundingBox box =
                                detection
                                    .getBoundingBox();

                            Rectangle r =
                                box.getBounds();


                            double x;
                            double y;
                            double width;
                            double height;


                            if (r.getX() <= 1.0
                                    && r.getY() <= 1.0
                                    && r.getWidth() <= 1.0
                                    && r.getHeight() <= 1.0) {

                                x =
                                    r.getX()
                                    * preview.getWidth();

                                y =
                                    r.getY()
                                    * preview.getHeight();

                                width =
                                    r.getWidth()
                                    * preview.getWidth();

                                height =
                                    r.getHeight()
                                    * preview.getHeight();

                            } else {

                                x =
                                    r.getX()
                                    * preview.getWidth()
                                    / YoloDetector.INPUT_SIZE;

                                y =
                                    r.getY()
                                    * preview.getHeight()
                                    / YoloDetector.INPUT_SIZE;

                                width =
                                    r.getWidth()
                                    * preview.getWidth()
                                    / YoloDetector.INPUT_SIZE;

                                height =
                                    r.getHeight()
                                    * preview.getHeight()
                                    / YoloDetector.INPUT_SIZE;
                            }


                            int ix =
                                (int) Math.round(x);

                            int iy =
                                (int) Math.round(y);

                            int iw =
                                (int) Math.round(width);

                            int ih =
                                (int) Math.round(height);


                            graphics.setColor(
                                new Color(
                                    0,
                                    255,
                                    140
                                )
                            );


                            graphics.drawRect(
                                ix,
                                iy,
                                iw,
                                ih
                            );


                            String label =
                                String.format(
                                    "%s %.0f%%",
                                    detection.getClassName(),
                                    detection.getProbability()
                                    * 100.0
                                );


                            int labelWidth =
                                graphics
                                    .getFontMetrics()
                                    .stringWidth(label)
                                + 12;


                            int labelY =
                                Math.max(
                                    24,
                                    iy
                                );


                            graphics.fillRect(
                                ix,
                                labelY - 24,
                                labelWidth,
                                26
                            );


                            graphics.setColor(
                                Color.BLACK
                            );


                            graphics.drawString(
                                label,
                                ix + 6,
                                labelY - 5
                            );
                        }


                        graphics.dispose();


                        Files.createDirectories(
                            ANALYSIS_PREVIEW
                                .getParent()
                        );


                        ImageIO.write(
                            preview,
                            "png",
                            ANALYSIS_PREVIEW
                                .toFile()
                        );


                        ContaminationAnalyzer
                            .QualityResult quality =
                                ContaminationAnalyzer
                                    .analyze(
                                        detections
                                    );


                        double elapsedMs =
                            (System.nanoTime()
                             - start)
                            / 1_000_000.0;


                        return new AnalysisResult(
                            quality.materialAreaPercent
                                .getOrDefault(
                                    "PLASTIC",
                                    0.0
                                ),

                            quality.materialAreaPercent
                                .getOrDefault(
                                    "METAL",
                                    0.0
                                ),

                            quality.materialAreaPercent
                                .getOrDefault(
                                    "GLASS",
                                    0.0
                                ),

                            quality.materialAreaPercent
                                .getOrDefault(
                                    "PAPER_CARDBOARD",
                                    0.0
                                ),

                            quality.materialAreaPercent
                                .getOrDefault(
                                    "NON_TARGET",
                                    0.0
                                ),

                            quality.purityPercent,

                            quality.contaminationPercent,

                            elapsedMs,

                            quality.status.toString()
                        );
                    }
                }
            };


        task.setOnSucceeded(
            event -> {

                AnalysisResult result =
                    task.getValue();


                plasticValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getPlastic()
                    )
                );


                metalValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getMetal()
                    )
                );


                glassValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getGlass()
                    )
                );


                paperValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getPaper()
                    )
                );


                nonTargetValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getNonTarget()
                    )
                );


                purityValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getPurity()
                    )
                );


                contaminationValue.setText(
                    String.format(
                        "%.1f%%",
                        result.getContamination()
                    )
                );


                processingValue.setText(
                    String.format(
                        "%.0f ms",
                        result.getProcessingTime()
                    )
                );


                String decision =
                    result.getDecision()
                        .replace(
                            '_',
                            ' '
                        );


                decisionValue.setText(
                    decision
                );


                /*
                 * Keep the selected image visible in
                 * the preview until final overlay
                 * rendering is added.
                 */
                analyzedImage.setImage(
                    new Image(
                        ANALYSIS_PREVIEW
                            .toUri()
                            .toString()
                        + "?v="
                        + System.nanoTime()
                    )
                );


                analysisPlaceholder
                    .setVisible(false);


                statusLabel.setText(
                    "Analysis complete — "
                    + decision
                );
            }
        );


        task.setOnFailed(
            event -> {

                Throwable error =
                    task.getException();


                decisionValue.setText(
                    "Analysis failed"
                );


                statusLabel.setText(
                    error == null
                    ? "Model inference failed"
                    : "Error: "
                      + error.getMessage()
                );


                if (error != null) {
                    error.printStackTrace();
                }
            }
        );


        Thread worker =
            new Thread(
                task,
                "waste-analysis-worker"
            );


        worker.setDaemon(true);
        worker.start();
    }

    private void clearResults() {

        plasticValue.setText("—");
        metalValue.setText("—");
        glassValue.setText("—");
        paperValue.setText("—");
        nonTargetValue.setText("—");

        purityValue.setText("—");
        contaminationValue.setText("—");
        processingValue.setText("—");

        decisionValue.setText(
            "Awaiting analysis"
        );
    }

    private void configureImageView(
            ImageView view) {

        view.setFitWidth(310);
        view.setFitHeight(270);
        view.setPreserveRatio(true);
        view.setSmooth(true);
    }

    private HBox resultRow(
            String text,
            Label value) {

        Label label = new Label(text);

        label.setStyle(
            "-fx-font-size: 13px;" +
            "-fx-text-fill: #5D706A;"
        );

        Region spacer = new Region();

        HBox.setHgrow(
            spacer,
            Priority.ALWAYS
        );

        HBox row =
            new HBox(10, label, spacer, value);

        row.setAlignment(Pos.CENTER_LEFT);

        return row;
    }

    private static Label valueLabel() {

        Label label = new Label("—");

        label.setStyle(
            "-fx-font-size: 13px;" +
            "-fx-font-weight: 600;" +
            "-fx-text-fill: #173F35;"
        );

        return label;
    }

    private Label cardTitle(String text) {

        Label label = new Label(text);

        label.setStyle(
            "-fx-font-size: 13px;" +
            "-fx-font-weight: 600;" +
            "-fx-text-fill: #536A63;"
        );

        return label;
    }

    private Label smallHeading(String text) {

        Label label = new Label(text);

        label.setStyle(
            "-fx-font-size: 14px;" +
            "-fx-font-weight: 600;" +
            "-fx-text-fill: #294B42;"
        );

        return label;
    }

    private Region divider() {

        Region line = new Region();

        line.setMinHeight(1);

        line.setStyle(
            "-fx-background-color: #E3EAE7;"
        );

        return line;
    }

    private void styleCard(VBox card) {

        card.setPadding(new Insets(20));

        card.setStyle(
            "-fx-background-color: white;" +
            "-fx-background-radius: 12;" +
            "-fx-border-color: #DEE7E3;" +
            "-fx-border-radius: 12;"
        );
    }

    private String primaryButton() {

        return
            "-fx-background-color: #1F6655;" +
            "-fx-text-fill: white;" +
            "-fx-font-size: 13px;" +
            "-fx-font-weight: 600;" +
            "-fx-background-radius: 7;" +
            "-fx-padding: 10 18 10 18;" +
            "-fx-cursor: hand;";
    }

    private HBox createStatusBar() {

        Label technology =
            new Label("Java • Deep Learning");

        technology.setStyle(
            "-fx-font-size: 12px;" +
            "-fx-text-fill: #71827D;"
        );

        statusLabel.setStyle(
            "-fx-font-size: 12px;" +
            "-fx-text-fill: #536963;"
        );

        Region spacer = new Region();

        HBox.setHgrow(
            spacer,
            Priority.ALWAYS
        );

        HBox footer =
            new HBox(
                15,
                statusLabel,
                spacer,
                technology
            );

        footer.setAlignment(Pos.CENTER_LEFT);

        footer.setPadding(
            new Insets(12, 36, 12, 36)
        );

        footer.setStyle(
            "-fx-background-color: white;" +
            "-fx-border-color: #E1E8E5;" +
            "-fx-border-width: 1 0 0 0;"
        );

        return footer;
    }

    public static void main(String[] args) {
        launch(args);
    }
}
