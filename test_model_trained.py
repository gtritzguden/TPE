import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2 

# --- 1. Configuration du nouveau modèle MediaPipe Tasks API ---
# Chemin vers le fichier que tu as exporté depuis Colab
model_path = "./my_model/gesture_recognizer.task"

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Création du reconnaisseur avec ton modèle personnalisé
options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,  # Mode image par image
    num_hands=1,
    min_hand_detection_confidence=0.5,
)
recognizer = GestureRecognizer.create_from_options(options)

# (Optionnel) Pour dessiner le squelette
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# --- 2. Configuration de la caméra RealSense ---
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

current_holding_gesture = "None"
thresh_choice = 15
hold_frames = 0
gestures_full = []
gestures_chosen = []
try:
    while len(gestures_chosen) < 4:
        # --- 3. Capture ---
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        frame = np.asanyarray(color_frame.get_data())
        # Miroir pour l'ergonomie
        frame = cv2.flip(frame, 1)

        # Convertir en RGB (requis par MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- 4. Formatage spécial pour la Tasks API ---
        # La nouvelle API requiert un objet mp.Image spécifique
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # --- 5. Reconnaissance du geste ---
        recognition_result = recognizer.recognize(mp_image)

        # --- 6. Affichage des résultats ---
        if recognition_result.gestures:
            # Récupérer le geste avec le plus haut score de confiance
            top_gesture = recognition_result.gestures[0][0]
            nom_geste = top_gesture.category_name
            score = top_gesture.score

            gestures_full.append(nom_geste)

            if nom_geste == current_holding_gesture:
                hold_frames += 1
            else:
                current_holding_gesture = nom_geste
                hold_frames = 1

            if hold_frames == thresh_choice and nom_geste != "None":
                nb_gestures = len(gestures_chosen)

                if nb_gestures % 2 == 0 and nom_geste in ["1", "2", "3"]:
                    gestures_chosen.append(nom_geste)

                elif nb_gestures % 2 == 1 and nom_geste in ["Fist", "palm"]:
                    gestures_chosen.append(nom_geste)
                else:
                    print("Mauvais Geste")

            # Afficher le nom du geste reconnu par ton IA
            texte = f"Geste: {nom_geste} ({score:.2f})"
            cv2.putText(
                frame, texte, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )

            # Dessiner les landmarks
            for hand_landmarks in recognition_result.hand_landmarks:
                # Utilisation directe de landmark_pb2
                hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                hand_landmarks_proto.landmark.extend(
                    [
                        landmark_pb2.NormalizedLandmark(
                            x=landmark.x, y=landmark.y, z=landmark.z
                        )
                        for landmark in hand_landmarks
                    ]
                )
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks_proto, mp_hands.HAND_CONNECTIONS
                )

        cv2.imshow("Custom AI Gesture - RealSense", frame)
        print(gestures_chosen)
        print(current_holding_gesture)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    print(gestures_chosen)
    pipeline.stop()
    cv2.destroyAllWindows()
