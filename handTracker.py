import cv2
import mediapipe as mp


class HandTracker:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.8, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.results = None

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(
                        img, handLms, self.mpHands.HAND_CONNECTIONS
                    )
        return img

    def findPosition(self, img, handNo=0, draw=True):
        lmList = []

        if self.results is None:
            return lmList
        if not self.results.multi_hand_landmarks:
            return lmList
        if handNo >= len(self.results.multi_hand_landmarks):
            return lmList

        myHand = self.results.multi_hand_landmarks[handNo]

        for id, lm in enumerate(myHand.landmark):
            h, w, c = img.shape
            cx = int(lm.x * w)
            cy = int(lm.y * h)
            lmList.append([id, cx, cy])

            if draw:
                cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        return lmList

    # FIX: renamed from getPostion (typo) to getPosition
    def getPosition(self, img, handNo=0, draw=True):
        lmList = self.findPosition(img, handNo, draw)
        points = []
        for lm in lmList:
            points.append((lm[1], lm[2]))
        return points

    def getUpFingers(self, img=None):
        fingers = [0, 0, 0, 0, 0]

        if self.results is None:
            return fingers
        if not self.results.multi_hand_landmarks:
            return fingers

        hand = self.results.multi_hand_landmarks[0]
        lm = hand.landmark

        # FIX: thumb detection now accounts for hand orientation after camera flip.
        # Compare wrist x vs pinky MCP x to determine which hand is visible,
        # then check thumb tip direction accordingly.
        wrist_x = lm[0].x
        pinky_mcp_x = lm[17].x
        if wrist_x < pinky_mcp_x:
            # Right hand (most common after flip)
            fingers[0] = 1 if lm[4].x > lm[3].x else 0
        else:
            # Left hand
            fingers[0] = 1 if lm[4].x < lm[3].x else 0

        # Index
        fingers[1] = 1 if lm[8].y < lm[6].y else 0
        # Middle
        fingers[2] = 1 if lm[12].y < lm[10].y else 0
        # Ring
        fingers[3] = 1 if lm[16].y < lm[14].y else 0
        # Pinky
        fingers[4] = 1 if lm[20].y < lm[18].y else 0

        return fingers