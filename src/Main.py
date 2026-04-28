from tkinter import *
import tkinter
from ultralytics import YOLO
from difflib import get_close_matches
import cv2
import os
import time
import threading

CONFIDENCE_THRESHOLD = 0.5
yolo_model = YOLO("../best.pt")
yolo_model.to("cpu")   # ✅ avoid GPU freeze
print("Model Loaded")

word_dictionary = [
    "APPLE","ABOUT","AFTER","AGAIN","AMAZING","AMONG","AMOUNT",
    "GOOD","GOING","GONE","GREAT","GIVE","GAME",
    "BOOK","BEST","BIG","BECAUSE","BEFORE",
    "MAKE","MORE","MOST","MONEY","MANY",
    "WORK","WORLD","WATER","WANT",
    "SOME","SOON","SMALL","SAY","SEE",
    "OPEN","OTHER","ONCE",
    "KNOW","KEEP",
    "COME","COMMON","COMPANY"
]

def detectSign(frame):
    frame_resized = cv2.resize(frame, (160, 160))  # ✅ faster

    results = yolo_model(frame_resized)  # ✅ faster than predict()
    probs = results[0].probs

    label = "unknown"
    confidence = 0

    if probs is not None:
        class_id = probs.top1
        confidence = probs.top1conf.item()
        label = yolo_model.names[class_id]

    if confidence < CONFIDENCE_THRESHOLD or label == "nothing":
        label = "unknown"

    return label, confidence


def signfromWebcam():
    camera = cv2.VideoCapture(0)

    previous_label = ""
    stable_count = 0
    last_prediction = ""
    display_label = ""
    typed_letters = ""
    last_added_time = 0
    last_processed_text = ""

    frame_count = 0

    while True:
        grabbed, frame = camera.read()

        if not grabbed or frame is None:
            continue   # ✅ don't close app

        start_time = time.time()

        frame_count += 1
        process_frame = (frame_count % 3 == 0)

        label = "unknown"
        confidence = 0

        if process_frame:
            label, confidence = detectSign(frame)

        # 🔥 DEBUG (important)
        print("RAW:", label, confidence)

        # RESET
        if label == "unknown":
            stable_count = 0
            last_prediction = ""
            display_label = ""
        else:
            if label == last_prediction:
                stable_count += 1
            else:
                stable_count = 0
                last_prediction = label

        # ACCEPT
        if stable_count >= 8 and confidence > 0.6 and label != previous_label:
            previous_label = label
            display_label = label

        # TYPE
        current_time = time.time()
        if display_label != "" and (current_time - last_added_time) > 2:
            typed_letters += display_label
            last_added_time = current_time

        typed_letters = typed_letters[-5:]

        # UI display
        if display_label != "":
            cv2.putText(frame, f"Prediction: {display_label}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2)

        # 🔴 show raw output (important)
        cv2.putText(frame, f"Raw: {label} ({confidence:.2f})",
                    (10, 200), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)

        # FPS
        time_diff = time.time() - start_time
        fps = int(1 / time_diff) if time_diff > 0 else 0

        cv2.putText(frame, f"FPS: {fps}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Typed: {typed_letters}",
                    (10, 130), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 0), 2)

        # Suggestions
        if typed_letters != "" and typed_letters != last_processed_text:
            suggestions = get_close_matches(
                typed_letters.upper(),
                word_dictionary,
                n=3,
                cutoff=0.4
            )
            last_processed_text = typed_letters
        else:
            suggestions = []

        cv2.putText(frame, f"Suggestions: {', '.join(suggestions)}",
                    (10, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

        cv2.imshow("Sign Language Prediction", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


# UI
main = tkinter.Tk()
main.title("Sign Language Detection")
main.geometry("600x300")

title = Label(main, text='Sign Language Detection')
title.config(bg='chocolate', fg='white',
             font=('times',16,'bold'),
             height=3, width=120)
title.place(x=0,y=5)

camButton = Button(
    main,
    text="Hand Sign from Webcam",
    command=lambda: threading.Thread(target=signfromWebcam).start()
)
camButton.place(x=200,y=150)
camButton.config(font=('times',13,'bold'))

main.config(bg='light salmon')
main.mainloop()