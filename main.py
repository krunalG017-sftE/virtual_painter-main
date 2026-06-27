import cv2
import mediapipe as mp
import numpy as np
import random

from handTracker import HandTracker


class ColorRect():
    def __init__(self, x, y, w, h, color, text='', alpha=0.5):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.color = color
        self.text = text
        self.alpha = alpha

    def drawRect(self, img, text_color=(255, 255, 255),
                 fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.8, thickness=2):
        alpha = self.alpha
        bg_rec = img[self.y: self.y + self.h, self.x: self.x + self.w]
        white_rect = np.ones(bg_rec.shape, dtype=np.uint8)
        white_rect[:] = self.color
        res = cv2.addWeighted(bg_rec, alpha, white_rect, 1 - alpha, 1.0)
        img[self.y: self.y + self.h, self.x: self.x + self.w] = res

        text_size = cv2.getTextSize(self.text, fontFace, fontScale, thickness)
        text_pos = (
            int(self.x + self.w / 2 - text_size[0][0] / 2),
            int(self.y + self.h / 2 + text_size[0][1] / 2)
        )
        cv2.putText(img, self.text, text_pos, fontFace, fontScale, text_color, thickness)

    def isOver(self, x, y):
        if (self.x + self.w > x > self.x) and (self.y + self.h > y > self.y):
            return True
        return False


# ---------- initialise detector & camera ----------
detector = HandTracker(detectionCon=0.8)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# ---------- canvas & drawing state ----------
canvas = np.zeros((720, 1280, 3), np.uint8)

px, py = 0, 0
color = (255, 0, 0)
brushSize = 5
eraserSize = 20

# ---------- UI elements ----------
colorsBtn = ColorRect(200, 0, 100, 100, (120, 255, 0), 'Colors')

colors = []
b = int(random.random() * 255)
g = int(random.random() * 255)
r = int(random.random() * 255)
colors.append(ColorRect(300, 0, 100, 100, (b, g, r)))
colors.append(ColorRect(400, 0, 100, 100, (0, 0, 255)))       # red
colors.append(ColorRect(500, 0, 100, 100, (255, 0, 0)))       # blue
colors.append(ColorRect(600, 0, 100, 100, (0, 255, 0)))       # green
colors.append(ColorRect(700, 0, 100, 100, (0, 255, 255)))     # yellow
colors.append(ColorRect(800, 0, 100, 100, (0, 0, 0), "Eraser"))

clear = ColorRect(900, 0, 100, 100, (100, 100, 100), "Clear")

pens = []
for i, penSize in enumerate(range(5, 25, 5)):
    pens.append(ColorRect(1100, 50 + 100 * i, 100, 100, (50, 50, 50), str(penSize)))

penBtn = ColorRect(1100, 0, 100, 50, color, 'Pen')
boardBtn = ColorRect(50, 0, 100, 100, (255, 255, 0), 'Board')
whiteBoard = ColorRect(50, 120, 1020, 580, (255, 255, 255), alpha=0.6)

# ---------- cooldown & visibility flags ----------
coolingCounter = 20
hideBoard = True
hideColors = True
hidePenSizes = True

# ---------- main loop ----------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    frame = cv2.flip(frame, 1)

    # FIX: decrement cooling counter every frame (was never decremented before)
    if coolingCounter:
        coolingCounter -= 1

    detector.findHands(frame)
    positions = detector.getPosition(frame, draw=False)
    upFingers = detector.getUpFingers(frame)

    if len(positions) < 9:
        # No hand — still draw UI
        cv2.putText(frame, "NO HAND DETECTED", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        ix, iy = positions[8]   # index finger tip

        # ── FIX: top-level split between drawing mode and UI/hover mode ──
        #
        # Drawing mode  : index finger UP, middle finger DOWN → paint on board
        # UI / hover mode: index finger UP, middle finger UP  → interact with buttons
        # Idle          : index finger DOWN                   → lift the pen

        if upFingers[1] and not upFingers[2]:
            # ── DRAWING MODE ──
            if whiteBoard.isOver(ix, iy) and not hideBoard:
                cv2.circle(frame, (ix, iy), brushSize, color, -1)
                if px == 0 and py == 0:
                    px, py = ix, iy
                if color == (0, 0, 0):
                    cv2.line(canvas, (px, py), (ix, iy), color, eraserSize)
                else:
                    cv2.line(canvas, (px, py), (ix, iy), color, brushSize)
                px, py = ix, iy
            else:
                # Index up but outside the board → treat as UI hover
                px, py = 0, 0

        elif upFingers[1] and upFingers[2]:
            # ── UI / SELECTION MODE (both index + middle up) ──
            px, py = 0, 0   # lift the pen

            # Pen sizes
            if not hidePenSizes:
                for pen in pens:
                    if pen.isOver(ix, iy):
                        brushSize = int(pen.text)
                        pen.alpha = 0
                    else:
                        pen.alpha = 0.5

            # Color swatches
            if not hideColors:
                for cb in colors:
                    if cb.isOver(ix, iy):
                        color = cb.color
                        cb.alpha = 0
                    else:
                        cb.alpha = 0.5

                if clear.isOver(ix, iy):
                    clear.alpha = 0
                    canvas = np.zeros((720, 1280, 3), np.uint8)
                else:
                    clear.alpha = 0.5

            # Colors toggle button
            if colorsBtn.isOver(ix, iy) and not coolingCounter:
                coolingCounter = 10
                colorsBtn.alpha = 0
                hideColors = not hideColors
                colorsBtn.text = 'Colors' if hideColors else 'Hide'
            else:
                colorsBtn.alpha = 0.5

            # Pen-size toggle button
            if penBtn.isOver(ix, iy) and not coolingCounter:
                coolingCounter = 10
                penBtn.alpha = 0
                hidePenSizes = not hidePenSizes
                penBtn.text = 'Pen' if hidePenSizes else 'Hide'
            else:
                penBtn.alpha = 0.5

            # Whiteboard toggle button
            if boardBtn.isOver(ix, iy) and not coolingCounter:
                coolingCounter = 10
                boardBtn.alpha = 0
                hideBoard = not hideBoard
                boardBtn.text = 'Board' if hideBoard else 'Hide'
            else:
                boardBtn.alpha = 0.5

        else:
            # Index finger is down → lift pen
            px, py = 0, 0

    # ---------- draw UI onto frame ----------
    colorsBtn.drawRect(frame)
    cv2.rectangle(frame, (colorsBtn.x, colorsBtn.y),
                  (colorsBtn.x + colorsBtn.w, colorsBtn.y + colorsBtn.h), (255, 255, 255), 2)

    boardBtn.drawRect(frame)
    cv2.rectangle(frame, (boardBtn.x, boardBtn.y),
                  (boardBtn.x + boardBtn.w, boardBtn.y + boardBtn.h), (255, 255, 255), 2)

    if not hideBoard:
        whiteBoard.drawRect(frame)
        canvasGray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, imgInv = cv2.threshold(canvasGray, 20, 255, cv2.THRESH_BINARY_INV)
        imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, imgInv)
        frame = cv2.bitwise_or(frame, canvas)

    if not hideColors:
        for c in colors:
            c.drawRect(frame)
            cv2.rectangle(frame, (c.x, c.y), (c.x + c.w, c.y + c.h), (255, 255, 255), 2)
        clear.drawRect(frame)
        cv2.rectangle(frame, (clear.x, clear.y),
                      (clear.x + clear.w, clear.y + clear.h), (255, 255, 255), 2)

    penBtn.color = color
    penBtn.drawRect(frame)
    cv2.rectangle(frame, (penBtn.x, penBtn.y),
                  (penBtn.x + penBtn.w, penBtn.y + penBtn.h), (255, 255, 255), 2)

    if not hidePenSizes:
        for pen in pens:
            pen.drawRect(frame)
            cv2.rectangle(frame, (pen.x, pen.y),
                          (pen.x + pen.w, pen.y + pen.h), (255, 255, 255), 2)

    cv2.imshow('Virtual Painter', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
