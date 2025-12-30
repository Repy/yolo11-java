package info.repy.java.yolo11;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.opencv.opencv_java;
import org.opencv.core.*;

import org.junit.jupiter.api.Test;
import org.opencv.highgui.HighGui;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.InputStream;
import java.util.List;

class MainTest {
    static{
        Loader.load(opencv_java.class);
    }

    byte[] getData(String path) {
        try (InputStream is = getClass().getResourceAsStream(path)) {
            if (is == null) {
                throw new IllegalArgumentException("Resource not found: " + path);
            }
            return is.readAllBytes();
        } catch (java.io.IOException e) {
            throw new RuntimeException("Failed to read resource: " + path, e);
        }
    }

    Mat getImageData(String path) {
       return Imgcodecs.imdecode(new MatOfByte(getData(path)), Imgcodecs.IMREAD_COLOR);
    }

    void execute(Detection model, String path) {
        Mat mat = getImageData(path);
        List<DetectObject> de = model.detect(mat, 0.5f, 0.7f);
        model.drawDetectedObjects(mat, de);
        HighGui.imshow("test", mat);
        HighGui.waitKey(1000);
        mat.release();
    }

    @Test
    void modelTest() {
        String[] list = new String[]{
            "/image/image-6SywYsqXS_KZAixpY8g3-.jpg",
            "/image/image-42QAGrz8KncTXsLzbEpcU.jpg",
            "/image/image-67HWWLUfQ_CuUw3vDb0zE.jpg",
            "/image/image-AVop21whg3S_qUN-5xl9_.jpg",
            "/image/image-hbt81ptsMPjQ0IVlMUPvd.jpg",
            "/image/image-lHt1zBuLmiNgprpK1hTeW.jpg",
            "/image/image-PYYjX8WGIh96r6AY72R3j.jpg",
            "/image/image-tQAjUTJXICEr1yciUurtd.jpg",
            "/image/image-wSb7s6e3y3D5PhYRvlXb8.jpg",
            "/image/image-zXChNfDL6MYLrRm_2VvQ3.jpg",
        };

        Detection model;
        model = new Detection("src/test/resources/model/yolo11s_480.onnx", Detection.MODEL_IMAGE_SIZE_480);
        for (String path : list) execute(model, path);
        model = new Detection(getData("/model/yolo11n_480.onnx"), Detection.MODEL_IMAGE_SIZE_480);
        for (String path : list) execute(model, path);
        model = new Detection(getData("/model/yolo11n_640.onnx"), Detection.MODEL_IMAGE_SIZE_640);
        for (String path : list) execute(model, path);

    }

    @Test
    void camera() {
        Camera cam = new Camera();
        for (int i = 0; i < 10; i++) {
            Mat image = cam.getImage();
            Detection model = new Detection("src/test/resources/model/yolo11n_480.onnx", Detection.MODEL_IMAGE_SIZE_480);
            List<DetectObject> dit = model.detect(image, 0.5f, 0.7f);
            model.drawDetectedObjects(image, dit);
            HighGui.imshow("test", image);
            HighGui.waitKey(1000);
            image.release();
        }
    }
}
