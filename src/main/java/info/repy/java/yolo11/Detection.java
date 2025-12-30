package info.repy.java.yolo11;

import org.opencv.core.*;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Layer;
import org.opencv.dnn.Net;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;

public class Detection {
    private final Net model;
    private final int modelImageSize;

    public static final int
            MODEL_IMAGE_SIZE_360 = 360,
            MODEL_IMAGE_SIZE_480 = 480,
            MODEL_IMAGE_SIZE_640 = 640;

    public Detection(String onnxFile, int modelImageSize) {
        this(Dnn.readNetFromONNX(onnxFile), modelImageSize);
    }

    public Detection(MatOfByte buffer, int modelImageSize) {
        this(Dnn.readNetFromONNX(buffer), modelImageSize);
    }

    public Detection(byte[] buffer, int modelImageSize) {
        this(Dnn.readNetFromONNX(new MatOfByte(buffer)), modelImageSize);
    }

    private Detection(Net net, int modelImageSize) {
        net.setPreferableBackend(Dnn.DNN_BACKEND_OPENCV);
        net.setPreferableTarget(Dnn.DNN_TARGET_CPU);
        Layer a = net.getLayer(net.getLayerId(net.getLayerNames().get(0)));
        this.model = net;
        this.modelImageSize = modelImageSize;
    }

    public List<DetectObject> detect(byte[] imageData, float scoreThreshold, float nmsThreshold) {
        Mat src = Imgcodecs.imdecode(new MatOfByte(imageData), Imgcodecs.IMREAD_COLOR);
        return detect(src, scoreThreshold, nmsThreshold);
    }

    public List<DetectObject> detect(String imageFile, float scoreThreshold, float nmsThreshold) {
        Mat src = Imgcodecs.imread(imageFile);
        return detect(src, scoreThreshold, nmsThreshold);
    }

    public List<DetectObject> detect(Mat src, float scoreThreshold, float nmsThreshold) {
        Size srcSize = src.size();

        Mat resized = new Mat();
        double maxSize = Math.max(srcSize.width, srcSize.height);
        Core.copyMakeBorder(src, resized, 0, (int) (maxSize - srcSize.height), 0, (int) (maxSize - srcSize.width), Core.BORDER_CONSTANT, new Scalar(0, 0, 0));
        double scale = maxSize / this.modelImageSize;

        Mat blob = Dnn.blobFromImage(resized, 1.0 / 255.0, new Size(this.modelImageSize, this.modelImageSize), new Scalar(0, 0, 0), true, false);

        ArrayList<Mat> outputs = new ArrayList<>();
        this.model.setInput(blob);
        this.model.forward(outputs, this.model.getUnconnectedOutLayersNames());

        Mat out = outputs.get(0);

        if (out.dims() != 3) {
            throw new RuntimeException("Expected 3D output tensor.");
        }
        int d0 = out.size(0);
        int d1 = out.size(1);
        int d2 = out.size(2);

        if (!(d0 == 1 && d1 == 84 && d2 > 0)) {
            throw new RuntimeException("Unexpected output shape.");
        }
        Mat reshaped = out.reshape(1, new int[]{d1, d2});
        Mat transposed = new Mat();
        Core.transpose(reshaped, transposed);

        Mat m = new Mat();
        transposed.convertTo(m, CvType.CV_32FC1);
        int rows = m.rows();
        int cols = m.cols();

        float[] data = new float[rows * cols];
        m.get(0, 0, data);

        Rect2d[] listOfBoxes = new Rect2d[rows];
        float[] listOfScores = new float[rows];
        int[] listOfClasses = new int[rows];

        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            float x = data[base + 0];
            float y = data[base + 1];
            float w = data[base + 2];
            float h = data[base + 3];
            base = base + 4;

            int maxClass = -1;
            float maxScore = 0.0f;
            for (int c = 0; c < cols - 4; c++) {
                float score = data[base + c];
                if (score > maxScore) {
                    maxScore = score;
                    maxClass = c;
                }
            }

            listOfBoxes[i] = new Rect2d(x - w / 2, y - h / 2, w, h);
            listOfScores[i] = maxScore;
            listOfClasses[i] = maxClass;
        }

        MatOfInt indexes = new MatOfInt();
        Dnn.NMSBoxes(new MatOfRect2d(listOfBoxes), new MatOfFloat(listOfScores), scoreThreshold, nmsThreshold, indexes);

        ArrayList<DetectObject> ret = new ArrayList<>();
        if (indexes.empty()) return ret;
        for (int index : indexes.toArray()) {
            Rect2d box = listOfBoxes[index];
            ret.add(new DetectObject(box.x * scale, box.y * scale, box.width * scale, box.height * scale, listOfClasses[index], listOfScores[index]));
        }

        return ret;
    }

    public void drawDetectedObjects(Mat src, List<DetectObject> detected) {
        Scalar[] colors = new Scalar[]{
                new Scalar(255, 0, 0),
                new Scalar(0, 255, 0),
                new Scalar(0, 0, 255),
                new Scalar(255, 255, 0),
                new Scalar(0, 255, 255),
                new Scalar(255, 0, 255),
                new Scalar(196, 0, 0),
                new Scalar(0, 196, 0),
                new Scalar(0, 0, 196),
                new Scalar(196, 196, 0),
                new Scalar(0, 196, 196),
                new Scalar(196, 0, 196),
        };
        for (DetectObject obj : detected) {
            Imgproc.rectangle(src, new Point(obj.getX(), obj.getY()), new Point(obj.getX() + obj.getW(), obj.getY() + obj.getH()), colors[obj.getClassId() % colors.length], 2);
        }
    }

}
