package info.repy.java.yolo11;

import org.opencv.core.Mat;
import org.opencv.videoio.VideoCapture;

public class Camera {
    private VideoCapture video = null;

    public Camera() {
        this(0);
    }

    public Camera(int index) {
        this.video = new org.opencv.videoio.VideoCapture(index);
        if (!this.video.isOpened()) throw new RuntimeException("Camera not found");
    }

    public Mat getImage() {
        if (!this.video.isOpened()) throw new RuntimeException("Camera not found");
        Mat mat = new Mat();
        boolean isRead = this.video.read(mat);
        if (!isRead) throw new RuntimeException("Camera can't read image");
        return mat;
    }
}
