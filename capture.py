# capture.py  —  usage: python capture.py Peace
import cv2, os, sys, time

label = sys.argv[1]
out = os.path.join("dataset", label)
os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(0)
count = len(os.listdir(out))
burst = False

while True:
    ok, frame = cap.read()
    if not ok: break
    if burst:
        cv2.imwrite(f"{out}/{label}_{count:04d}.jpg", frame)
        count += 1
        time.sleep(0.1)
    shown = frame.copy()
    cv2.putText(shown, f"{label}: {count}  [space=start/stop, q=quit]",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("capture", shown)
    k = cv2.waitKey(1) & 0xFF
    if k == ord(' '): burst = not burst
    if k == ord('q'): break

cap.release(); cv2.destroyAllWindows()
