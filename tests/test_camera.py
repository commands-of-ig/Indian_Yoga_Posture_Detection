
import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Unable to access webcam.")
    raise SystemExit(1)

print("Webcam started successfully.")
print("Press Q to exit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Unable to capture frame.")
            break

        frame = cv2.flip(frame, 1)

        cv2.putText(
            frame,
            "Yoga AI - Camera Test",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Webcam closed successfully.")
