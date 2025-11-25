import cv2
import mediapipe as mp
import math
import time

from pynput.mouse import Controller, Button
import pyautogui


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

mouse = Controller()
pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


smooth_x, smooth_y = 0, 0
alpha = 0.75


cursor_enabled = False
current_gesture = None
last_action_time = 0
ACTION_COOLDOWN = 0.5


prev_palm_x = None
SWIPE_SPEED = 0.05


dragging = False


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def now():
    return time.time()

def ready_for_new():
    return current_gesture is None and (now() - last_action_time > ACTION_COOLDOWN)

def set_gesture(name):
    global current_gesture, last_action_time
    current_gesture = name
    last_action_time = now()

def reset_gesture():
    global current_gesture
    current_gesture = None

def is_fist(lm):
    return (
        lm[8].y > lm[6].y and
        lm[12].y > lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
    )

def is_open_hand(lm):
    return (
        lm[8].y < lm[6].y and
        lm[12].y < lm[10].y and
        lm[16].y < lm[14].y and
        lm[20].y < lm[18].y
    )

def is_one_finger_click(lm):
    return (
        lm[8].y < lm[6].y and
        lm[12].y > lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
    )

def is_two_fingers_right_click(lm):
    return (
        lm[8].y < lm[6].y and
        lm[12].y < lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
    )

def is_mute_tss(lm):

    return (
        lm[8].y < lm[6].y and
        abs(lm[4].x - lm[8].x) < 0.05 and
        lm[12].y > lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
    )



with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            lm = hand.landmark
            mp_drawing.draw_landmarks(frame, hand)

            index = lm[8]
            thumb = lm[4]
            pinch_d = dist(index, thumb)


            if is_fist(lm):
                cursor_enabled = False
                reset_gesture()
                if dragging:
                    mouse.release(Button.left)
                dragging = False
                prev_palm_x = None

                cv2.putText(frame, "Reset / Cursor OFF", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255),2)
                cv2.imshow("Hand Control (PRO)", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            if is_open_hand(lm) and not cursor_enabled:
                cursor_enabled = True
                reset_gesture()
                cv2.putText(frame, "Cursor ON", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),2)


            if cursor_enabled:
                cx = lm[9].x * screen_w
                cy = lm[9].y * screen_h

                smooth_x = smooth_x * alpha + cx * (1 - alpha)
                smooth_y = smooth_y * alpha + cy * (1 - alpha)

                mouse.position = (smooth_x, smooth_y)


            if cursor_enabled and pinch_d < 0.03:
                cv2.putText(frame, "Pinch: DRAG", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,200,255), 2)
                if not dragging:
                    mouse.press(Button.left)
                    dragging = True
            else:
                if dragging and pinch_d > 0.04:
                    mouse.release(Button.left)
                    dragging = False


            if cursor_enabled and ready_for_new():


                if is_one_finger_click(lm):
                    set_gesture("left_click")
                    cv2.putText(frame, "Left Click", (20, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
                    mouse.click(Button.left)


                elif is_two_fingers_right_click(lm):
                    set_gesture("right_click")
                    cv2.putText(frame, "✌Right Click", (20, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,(200,0,200),2)
                    mouse.click(Button.right)


                elif is_mute_tss(lm):
                    set_gesture("mute")
                    cv2.putText(frame, "Mute", (20, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,(255,0,100),2)
                    pyautogui.press("volumemute")


            if cursor_enabled and pinch_d < 0.03:
                palm_y = lm[0].y


                if palm_y - lm[9].y > 0.06:
                    mouse.scroll(0, -3)   # сильний скрол вниз
                    cv2.putText(frame, "Scroll ↓", (20, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,255),2)


                if lm[9].y - palm_y > 0.06:
                    mouse.scroll(0, 3)    # сильний скрол вверх
                    cv2.putText(frame, "Scroll ↑", (20, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,255),2)


            palm_x = lm[0].x
            if prev_palm_x is not None and cursor_enabled and ready_for_new():
                speed_x = palm_x - prev_palm_x

                if speed_x > SWIPE_SPEED:
                    set_gesture("swipe_right")
                    cv2.putText(frame, "Swipe Right", (20, 280),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,255),2)
                    pyautogui.hotkey("ctrl","right")

                elif speed_x < -SWIPE_SPEED:
                    set_gesture("swipe_left")
                    cv2.putText(frame, "Swipe Left", (20, 280),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,255),2)
                    pyautogui.hotkey("ctrl","left")

            prev_palm_x = palm_x

        cv2.imshow("Hand Control (PRO)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
