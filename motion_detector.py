import cv2

cap = cv2.VideoCapture(0)

# Read initial frames
ret, prev_frame = cap.read()
ret, curr_frame = cap.read()

prev_frame = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
curr_frame = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

while True:
    ret, next_frame = cap.read()
    if not ret:
        break

    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

    # Optional: reduce noise
    prev_blur = cv2.GaussianBlur(prev_frame, (5, 5), 0)
    curr_blur = cv2.GaussianBlur(curr_frame, (5, 5), 0)
    next_blur = cv2.GaussianBlur(next_gray, (5, 5), 0)

    # Frame differences
    diff1 = cv2.absdiff(curr_blur, prev_blur)
    diff2 = cv2.absdiff(next_blur, curr_blur)
    motion_mask = cv2.bitwise_or(diff1, diff2)

    # Threshold
    thresh = cv2.threshold(motion_mask, 30, 255, cv2.THRESH_BINARY)[1]

    # Contours
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) < 100:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(next_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(next_frame, "Motion Detected", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Show frames
    cv2.imshow("Threshold", thresh)
    cv2.imshow("Motion Mask", motion_mask)
    cv2.imshow("Output", next_frame)

    # Update frames
    prev_frame = curr_frame
    curr_frame = next_gray

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()