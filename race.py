import time, random, math, sys
import cv2
import mediapipe as mp
import pygame

# ---------------- CONFIG ----------------
CAM_W, CAM_H = 320, 240
FPS = 30

LANES = 4
LANE_PADDING = 60
SCREEN_W, SCREEN_H = 480, 640

CAR_W, CAR_H = 48, 72
OB_W, OB_H = 60, 40

WAVE_INTERVAL = 0.7
MIN_VERTICAL_GAP = 180

PLAYER_SPEED_MIN = 0.0
PLAYER_SPEED_MAX = 4.0
PLAYER_ACCEL = 0.06
PLAYER_BRAKE = 0.08
PLAYER_DECAY = 0.005

OB_BASE_MIN = 2.2
OB_BASE_MAX = 4.6

# Gesture thresholds
FIST_THUMB_IDX = 0.2
FIST_MID_PINKY = 0.15
PALM_MID_PINKY = 0.3
SMOOTH_ALPHA = 0.6
REQ_VISIBLE_FRAMES = 3
HAND_MOVE_THRESHOLD = 0.08  # horizontal movement to switch lane

# ---------------- INITIALIZE PYGAME ----------------
pygame.init()
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("Traffic Racer - 4 Lanes")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 26)

lane_width = (SCREEN_W - 2*LANE_PADDING) / LANES
lanes_x = [int(LANE_PADDING + lane_width*i + lane_width/2 - CAR_W/2) for i in range(LANES)]
lane_centers = [LANE_PADDING + lane_width*i + lane_width/2 for i in range(LANES)]

WHITE, YELLOW, RED, GREEN = (255,255,255),(220,180,40),(220,40,40),(40,200,60)

# ---------------- LOAD IMAGES ----------------
try:
    player_img = pygame.image.load("images/player_car.png").convert_alpha()
    player_img = pygame.transform.scale(player_img, (CAR_W, CAR_H))
    obstacle_img = pygame.image.load("images/obstacle_car.png").convert_alpha()
    obstacle_img = pygame.transform.scale(obstacle_img, (OB_W, OB_H))
    background_img = pygame.image.load("images/road.jpg").convert_alpha()
    background_img = pygame.transform.scale(background_img, (SCREEN_W, SCREEN_H))
except:
    player_img = pygame.Surface((CAR_W, CAR_H)); player_img.fill(GREEN)
    obstacle_img = pygame.Surface((OB_W, OB_H)); obstacle_img.fill(RED)
    background_img = pygame.Surface((SCREEN_W, SCREEN_H)); background_img.fill((50,50,50))

# ---------------- MEDIA PIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       model_complexity=0,
                       min_detection_confidence=0.55,
                       min_tracking_confidence=0.55)

# ---------------- GAME STATE ----------------
player_lane = 1
player_x = lanes_x[player_lane]
player_y = SCREEN_H - CAR_H - 18
player_speed_lerp = 0.2

obstacles = []
last_wave = time.time()
score = 0
highscore = 0
player_speed = 0.0
game_over = False
menu_choice = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

gesture_x_smooth = None
hand_visible_frames = 0
last_hand_x = None
start_time = time.time()

# ---------------- HELPERS ----------------
def draw_text(surf, text, x, y, color=WHITE):
    surf.blit(font.render(text, True, color), (x,y))

def can_place_y(y):
    for ob in obstacles:
        if abs(ob['y'] - y) < MIN_VERTICAL_GAP:
            return False
    return True

def spawn_wave(elapsed):
    global obstacles
    if elapsed < 20: num_cars = 1
    elif elapsed < 50: num_cars = 2
    else: num_cars = 3

    placed = 0
    attempts = 0
    while placed < num_cars and attempts < 20:
        lane = random.randint(0, LANES-1)
        y = -random.randint(200, 400)
        if can_place_y(y):
            obstacles.append({
                'lane': lane,
                'x': lanes_x[lane],
                'y': y,
                'rect': pygame.Rect(lanes_x[lane], int(y), OB_W, OB_H),
                'base_speed': random.uniform(OB_BASE_MIN, OB_BASE_MAX)
            })
            placed += 1
        attempts += 1

# ---------------- MAIN LOOP ----------------
try:
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                raise KeyboardInterrupt()

        # ---- CAPTURE HAND GESTURE ----
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        hand_x, fist, open_palm = None, False, False

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark
            hand_x = lm[8].x
            d_thumb_idx = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
            d_mid_pinky = math.hypot(lm[12].x - lm[20].x, lm[12].y - lm[20].y)
            fist = d_thumb_idx < FIST_THUMB_IDX and d_mid_pinky < FIST_MID_PINKY
            open_palm = d_mid_pinky > PALM_MID_PINKY
            hand_visible_frames += 1

            # ---- Detect lane switch gesture ----
            if last_hand_x is not None:
                move = hand_x - last_hand_x
                if move > HAND_MOVE_THRESHOLD and player_lane < LANES-1:
                    player_lane += 1
                elif move < -HAND_MOVE_THRESHOLD and player_lane > 0:
                    player_lane -= 1
            last_hand_x = hand_x
        else:
            hand_visible_frames = 0
            gesture_x_smooth = None
            last_hand_x = None

        player_x += (lanes_x[player_lane] - player_x) * player_speed_lerp
        player_rect = pygame.Rect(int(player_x), player_y, CAR_W, CAR_H)

        # ---- Handle player speed ----
        if hand_visible_frames >= REQ_VISIBLE_FRAMES:
            if fist:
                player_speed = min(PLAYER_SPEED_MAX, player_speed + PLAYER_ACCEL)
            elif open_palm:
                player_speed = max(PLAYER_SPEED_MIN, player_speed - PLAYER_BRAKE)
            else:
                player_speed = max(0.0, player_speed - PLAYER_DECAY)
        else:
            player_speed = max(0.0, player_speed - PLAYER_DECAY)

        elapsed = time.time() - start_time
        if time.time() - last_wave > WAVE_INTERVAL:
            spawn_wave(elapsed)
            last_wave = time.time()

        # ---- Move obstacles ----
        to_remove = []
        for ob in obstacles:
            ob_speed = ob['base_speed'] + player_speed
            ob['y'] += ob_speed
            ob['rect'].y = int(ob['y'])
            if player_rect.colliderect(ob['rect']):
                game_over = True
            if ob['y'] > SCREEN_H + 80:
                to_remove.append(ob)
                score += 1
        for r in to_remove:
            obstacles.remove(r)

        # ---- DRAW ----
        screen.blit(background_img, (0,0))

        # draw lanes
        for i in range(1, LANES):
            pygame.draw.line(screen, WHITE, (LANE_PADDING + lane_width*i, 0), (LANE_PADDING + lane_width*i, SCREEN_H), 3)

        # draw cars
        screen.blit(player_img, (player_x, player_y))
        for ob in obstacles:
            screen.blit(obstacle_img, (ob['x'], ob['y']))

        # draw UI
        draw_text(screen,f"Score: {score}",10,8)
        draw_text(screen,f"High: {highscore}",10,34)
        draw_text(screen,f"PlySpd: {player_speed:.2f}",10,60)
        draw_text(screen,"Fist = speed up | Palm = slow down | Move hand L/R to switch lanes",10,SCREEN_H-28)

        # ---- GAME OVER ----
        if game_over:
            screen.fill((20,20,20))
            draw_text(screen,"GAME OVER",SCREEN_W//2-70,40,YELLOW)
            draw_text(screen,f"Your Score: {score}",SCREEN_W//2-90,120)
            draw_text(screen,f"High Score: {highscore}",SCREEN_W//2-90,150)

            # menu selection
            menu_choice_candidate = menu_choice
            if hand_x is not None:
                menu_choice_candidate = 0 if hand_x < 0.5 else 1

            draw_text(screen,"<< CONTINUE",SCREEN_W//2-140,SCREEN_H//2+20, GREEN if menu_choice_candidate==0 else WHITE)
            draw_text(screen,"EXIT >>",SCREEN_W//2+40,SCREEN_H//2+20, RED if menu_choice_candidate==1 else WHITE)
            draw_text(screen,"Move palm left/right to choose. FIST = confirm",10,SCREEN_H-40)

            if fist and hand_visible_frames >= REQ_VISIBLE_FRAMES:
                menu_choice = menu_choice_candidate
                if menu_choice == 0:
                    obstacles.clear()
                    player_lane = 1
                    player_x = lanes_x[player_lane]
                    player_speed = 0.0
                    score = 0
                    game_over = False
                    start_time = time.time()
                    last_wave = time.time()
                else:
                    break

        pygame.display.flip()
        clock.tick(FPS)

except KeyboardInterrupt:
    pass
finally:
    cap.release()
    hands.close()
    pygame.quit()
    sys.exit()
