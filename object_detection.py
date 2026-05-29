import cv2
import numpy as np
import time

# ─── Classes ─────────────────────────────────────────────────────
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(CLASSES), 3), dtype=np.uint8)

# ─── Load Model ──────────────────────────────────────────────────
print("Loading MobileNet SSD model...")
net = cv2.dnn.readNetFromCaffe("deploy.prototxt",
                                "mobilenet_iter_73000.caffemodel")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
print("Model loaded successfully!")

# ─── Tracking ────────────────────────────────────────────────────
track_history = {}
prev_centers  = {}
next_id       = 0

def assign_id(cx, cy, label):
    global next_id
    for tid, (px, py, pl) in list(prev_centers.items()):
        dist = np.sqrt((cx-px)**2 + (cy-py)**2)
        if dist < 80 and pl == label:
            prev_centers[tid] = (cx, cy, label)
            return tid
    nid = next_id
    next_id += 1
    prev_centers[nid] = (cx, cy, label)
    return nid

# ─── Open Webcam ─────────────────────────────────────────────────
print("Opening webcam...")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("ERROR: Cannot open webcam!")
    exit()

print("Webcam opened! Press Q to quit.")

fps         = 0
fps_timer   = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    frame_count += 1

    if time.time() - fps_timer >= 1.0:
        fps         = frame_count
        frame_count = 0
        fps_timer   = time.time()

    # ─── Detection ───────────────────────────────────────────────
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        0.007843, (300, 300), 127.5
    )
    net.setInput(blob)
    detections = net.forward()

    object_counts = {}
    current_ids   = {}

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < 0.45:
            continue

        class_id = int(detections[0, 0, i, 1])
        if class_id >= len(CLASSES):
            continue

        label = CLASSES[class_id]
        color = [int(c) for c in COLORS[class_id]]

        x1 = int(detections[0, 0, i, 3] * w)
        y1 = int(detections[0, 0, i, 4] * h)
        x2 = int(detections[0, 0, i, 5] * w)
        y2 = int(detections[0, 0, i, 6] * h)

        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w, x2); y2 = min(h, y2)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        tid = assign_id(cx, cy, label)
        current_ids[tid] = True

        if tid not in track_history:
            track_history[tid] = []
        track_history[tid].append((cx, cy))
        if len(track_history[tid]) > 30:
            track_history[tid].pop(0)

        object_counts[label] = object_counts.get(label, 0) + 1

        # ─── Draw trail ──────────────────────────────────────────
        pts = track_history[tid]
        for j in range(1, len(pts)):
            cv2.line(frame, pts[j-1], pts[j], color, 2)

        # ─── Bounding box ────────────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ─── Corner accents ──────────────────────────────────────
        clen = 18
        ct   = 3
        cv2.line(frame, (x1, y1), (x1+clen, y1), color, ct)
        cv2.line(frame, (x1, y1), (x1, y1+clen), color, ct)
        cv2.line(frame, (x2, y1), (x2-clen, y1), color, ct)
        cv2.line(frame, (x2, y1), (x2, y1+clen), color, ct)
        cv2.line(frame, (x1, y2), (x1+clen, y2), color, ct)
        cv2.line(frame, (x1, y2), (x1, y2-clen), color, ct)
        cv2.line(frame, (x2, y2), (x2-clen, y2), color, ct)
        cv2.line(frame, (x2, y2), (x2, y2-clen), color, ct)

        # ─── Label ───────────────────────────────────────────────
        txt = f"{label} #{tid}  {confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(
            txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1-th-14), (x1+tw+8, y1), color, -1)
        cv2.putText(frame, txt, (x1+4, y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

        # ─── Center dot ──────────────────────────────────────────
        cv2.circle(frame, (cx, cy), 5, color, -1)
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1)

    # Clean old IDs
    for tid in list(prev_centers.keys()):
        if tid not in current_ids:
            del prev_centers[tid]

    # ─── Dashboard ───────────────────────────────────────────────
    panel_h = 60 + len(object_counts) * 26
    panel_h = max(panel_h, 90)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (250, panel_h), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (0, 0), (250, panel_h), (80, 40, 180), 1)

    cv2.putText(frame, "CodeAlpha AI Internship",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (180, 100, 255), 2)

    cv2.putText(frame,
                f"FPS: {fps}   Total: {sum(object_counts.values())}",
                (8, 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (100, 255, 100), 1)

    y_off = 68
    for obj_name, count in object_counts.items():
        cid   = CLASSES.index(obj_name) if obj_name in CLASSES else 0
        color = [int(c) for c in COLORS[cid]]
        cv2.putText(frame, f"  {obj_name}: {count}",
                    (8, y_off), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, color, 1)
        y_off += 24

    # ─── Bottom bar ──────────────────────────────────────────────
    cv2.rectangle(frame, (0, h-28), (w, h), (10, 10, 20), -1)
    cv2.putText(frame,
                "MobileNet SSD  |  Object Detection & Tracking  |  Press Q to Quit",
                (10, h-9), cv2.FONT_HERSHEY_SIMPLEX,
                0.44, (140, 140, 140), 1)

    cv2.imshow("CodeAlpha - Object Detection & Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")