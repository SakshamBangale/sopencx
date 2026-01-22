#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Cannot open webcam" << endl;
        return -1;
    }

    Ptr<BackgroundSubtractor> bg = createBackgroundSubtractorMOG2();
    Mat frame, mask;

    int stableFrames = 0;

    while (true) {
        cap >> frame;
        if (frame.empty())
            break;

        bg->apply(frame, mask);

        threshold(mask, mask, 200, 255, THRESH_BINARY);
        erode(mask, mask, Mat(), Point(-1, -1), 1);
        dilate(mask, mask, Mat(), Point(-1, -1), 2);

        vector<vector<Point>> contours;
        findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        string status = "ADJUST POSTURE";

        if (!contours.empty()) {
            auto largest = max_element(
                contours.begin(), contours.end(),
                [](const vector<Point>& a, const vector<Point>& b) {
                    return contourArea(a) < contourArea(b);
                });

            Rect body = boundingRect(*largest);
            rectangle(frame, body, Scalar(0, 255, 0), 2);

            float ratio = static_cast<float>(body.height) / body.width;

            if (ratio > 1.8) {
                stableFrames++;
                if (stableFrames > 30)
                    status = "GOOD POSTURE";
            } else {
                stableFrames = 0;
            }
        }

        putText(frame,
                "Yoga Check: " + status,
                Point(20, 40),
                FONT_HERSHEY_SIMPLEX,
                1,
                status == "GOOD POSTURE" ? Scalar(0, 255, 0) : Scalar(0, 0, 255),
                2);

        putText(frame,
                "Pose: Mountain (Tadasana)",
                Point(20, 80),
                FONT_HERSHEY_SIMPLEX,
                0.8,
                Scalar(255, 255, 255),
                2);

        imshow("Yoga Posture Checker", frame);
        imshow("Mask", mask);

        if (waitKey(30) == 27)
            break;
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
