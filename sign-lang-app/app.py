import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
import time
from mediapipe import tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from capsule_layers import CapsuleLayer, Length

# Load the model once
@st.cache_resource
def load_model():
    try:
        # Try loading the fixed CapsNet model
        custom_objects = {
            'CapsuleLayer': CapsuleLayer,
            'Length': Length
        }
        model = tf.keras.models.load_model('capsnet_slt_model_fixed.h5', 
                                          custom_objects=custom_objects,
                                          safe_mode=False)
        return model, "CapsNet"
    except Exception as e:
        # Fallback to CNN model
        st.error(f"CapsNet loading error: {str(e)}")
        st.warning("Using CNN model as fallback")
        return tf.keras.models.load_model('sign_language_model.h5'), "CNN"

# Initialize MediaPipe Hands
@st.cache_resource
def init_mediapipe():
    # MediaPipe 0.10.x uses tasks API - we need to download the model file first
    # For now, use a simpler approach with opencv background subtraction
    return None

model, model_type = load_model()
hands = init_mediapipe()
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

st.title(f"🤟 Sign Language Detector ({model_type})")
st.write(f"Real-time sign language recognition using {model_type} model")

# Add test model button
with st.expander("🔍 Test Model & Debug"):
    st.write("✅ Model loaded successfully!")
    st.write(f"📐 Input shape: (1, 28, 28, 1)")
    st.write(f"🔤 Detects {len(labels)} letters: {', '.join(labels)}")
    
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Test with random data"):
            test_input = np.random.rand(1, 28, 28, 1)
            prediction = model.predict(test_input, verbose=0)
            idx = np.argmax(prediction)
            st.success(f"Prediction: {labels[idx]} ({prediction[0][idx]:.1%})")
            st.write("Top 5 predictions:")
            top5_idx = np.argsort(prediction[0])[-5:][::-1]
            for i in top5_idx:
                st.write(f"- {labels[i]}: {prediction[0][i]:.1%}")
    
    with col_b:
        if st.button("Test with all zeros"):
            test_input = np.zeros((1, 28, 28, 1))
            prediction = model.predict(test_input, verbose=0)
            idx = np.argmax(prediction)
            st.success(f"Prediction: {labels[idx]} ({prediction[0][idx]:.1%})")
    
    st.info("💡 If you always see O/P, the model might not be trained properly or preprocessing doesn't match training.")

# Start/Stop controls
if 'running' not in st.session_state:
    st.session_state.running = False
if 'save_next_frame' not in st.session_state:
    st.session_state.save_next_frame = False

# Flip webcam option
flip_camera = st.checkbox("🔄 Flip camera horizontally (un-mirror)", value=True)
st.caption("Enable if your gestures appear backwards")

col1, col2, col3 = st.columns(3)
with col1:
    if st.button('▶️ Start', disabled=st.session_state.running, width='stretch'):
        st.session_state.running = True
        st.rerun()
with col2:
    if st.button('⏹️ Stop', disabled=not st.session_state.running, width='stretch'):
        st.session_state.running = False
        st.rerun()
with col3:
    if st.button('📸 Save Frame', disabled=not st.session_state.running, width='stretch'):
        st.session_state.save_next_frame = True

st.info("🎨 Using HSV skin detection - extracts hand on black background!")

FRAME_WINDOW = st.empty()
prediction_text = st.empty()
debug_col1, debug_col2 = st.columns(2)
debug_roi = debug_col1.empty()
debug_processed = debug_col2.empty()
debug_info = st.empty()

if st.session_state.running:
    # Try multiple camera indices and backends
    cap = None
    camera_found = False
    
    # Try camera indices 0, 1, 2 with different backends
    for cam_idx in [0, 1, 2]:
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            try:
                test_cap = cv2.VideoCapture(cam_idx, backend)
                if test_cap.isOpened():
                    # Try to read a frame
                    for _ in range(5):  # Try multiple times
                        ret, frame = test_cap.read()
                        if ret and frame is not None and frame.size > 0:
                            frame_mean = frame.mean()
                            if frame_mean > 10:  # Not completely black
                                cap = test_cap
                                camera_found = True
                                st.success(f"✅ Camera {cam_idx} working! (Backend: {backend})")
                                break
                    if camera_found:
                        break
                    test_cap.release()
            except:
                pass
        if camera_found:
            break
    
    if not camera_found or cap is None:
        st.error("❌ No working camera found!")
        st.info("🔧 Troubleshooting:")
        st.info("• Close Teams/Zoom/Skype")
        st.info("• Check Windows Camera app works")
        st.info("• Grant camera permission to Python")
        st.session_state.running = False
    else:
        # Optimize camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 128)
        cap.set(cv2.CAP_PROP_CONTRAST, 128)
        cap.set(cv2.CAP_PROP_SATURATION, 128)
        
        frame_count = 0
        consecutive_failures = 0
        
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures > 5:
                    st.error("❌ Lost camera connection")
                    break
                time.sleep(0.1)
                continue
            
            consecutive_failures = 0
            
            # Flip frame if option is enabled (un-mirror)
            if flip_camera:
                frame = cv2.flip(frame, 1)
            
            cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), 2)
            cv2.putText(frame, "Place hand here", (110, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Predict every 10 frames
            if frame_count % 10 == 0:
                roi = frame[100:400, 100:400]
                
                # SKIN DETECTION - Extract hand using color-based segmentation
                # Convert to HSV for better skin detection
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                
                # Define skin color range in HSV (works for most skin tones)
                lower_skin = np.array([0, 20, 70], dtype=np.uint8)
                upper_skin = np.array([20, 255, 255], dtype=np.uint8)
                
                # Create mask for skin pixels
                skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
                
                # Apply morphological operations to clean up mask
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
                skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
                
                # Blur to smooth edges
                skin_mask = cv2.GaussianBlur(skin_mask, (3, 3), 0)
                
                # Check if hand is detected (mask has significant pixels)
                hand_pixels = cv2.countNonZero(skin_mask)
                hand_detected = hand_pixels > 1000  # At least 1000 skin pixels
                
                if hand_detected:
                    # Extract hand on black background
                    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    hand_only = cv2.bitwise_and(gray_roi, gray_roi, mask=skin_mask)
                    
                    # Make hand WHITE on black background (like training data!)
                    # Invert pixels where mask is active
                    hand_white = np.where(skin_mask > 0, 255 - hand_only, 0).astype(np.uint8)
                    
                    # Normalize brightness within hand region
                    if hand_white.max() > 0:
                        hand_pixels = hand_white[skin_mask > 0]
                        if len(hand_pixels) > 0 and hand_pixels.max() > hand_pixels.min():
                            # Stretch to use full 0-255 range for better contrast
                            hand_white[skin_mask > 0] = ((hand_pixels - hand_pixels.min()) / 
                                                          (hand_pixels.max() - hand_pixels.min()) * 255).astype(np.uint8)
                    
                    # Resize to 28x28
                    resized = cv2.resize(hand_white, (28, 28), interpolation=cv2.INTER_AREA)
                    
                    # Normalize for model
                    normalized = resized.astype('float32') / 255.0
                    input_data = normalized.reshape(1, 28, 28, 1)
                    
                    # Show preprocessing steps
                    debug_roi.image(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), caption="Original ROI", width=150)
                    debug_processed.image(resized, caption="Hand on Black (model input)", width=150, clamp=True)
                    
                    # Save frame if requested
                    if st.session_state.save_next_frame:
                        import os
                        os.makedirs('saved_frames', exist_ok=True)
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        cv2.imwrite(f'saved_frames/roi_{timestamp}.png', roi)
                        cv2.imwrite(f'saved_frames/skin_mask_{timestamp}.png', skin_mask)
                        cv2.imwrite(f'saved_frames/hand_white_{timestamp}.png', hand_white)
                        cv2.imwrite(f'saved_frames/resized_{timestamp}.png', resized)
                        prediction_text.success(f"✅ Frames saved at {timestamp}")
                        st.session_state.save_next_frame = False
                    
                    # Predict
                    prediction = model.predict(input_data, verbose=0)
                    idx = np.argmax(prediction)
                    confidence = prediction[0][idx]
                    
                    # Calculate stats for debugging
                    mean_brightness = np.mean(resized)
                    white_pixels_pct = (resized > 200).sum() / resized.size * 100
                    
                    # Show top 3 predictions
                    top3_idx = np.argsort(prediction[0])[-3:][::-1]
                    debug_text = f"Mean: {mean_brightness:.0f} | White%: {white_pixels_pct:.1f} | Top 3: "
                    for i in top3_idx:
                        debug_text += f"{labels[i]}({prediction[0][i]:.0%}) "
                    debug_info.text(debug_text)
                    
                    if idx < len(labels) and confidence > 0.7:
                        letter = labels[idx]
                        cv2.putText(frame, f"{letter}", (50, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
                        prediction_text.success(f"**{letter}** ({confidence:.0%})")
                    else:
                        cv2.putText(frame, "Low confidence", (50, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                        prediction_text.warning(f"Unclear gesture (best: {labels[idx]} {confidence:.0%})")
                else:
                    # No hand detected
                    cv2.putText(frame, "No hand detected", (50, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    prediction_text.info(f"🖐️ No hand detected in green box")
                    debug_info.text(f"Pixels: {hand_pixels} (need >1000)")
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame_rgb, width='stretch')
            
            frame_count += 1
            time.sleep(0.03)
        
        cap.release()
else:
    FRAME_WINDOW.info("👆 Click Start to begin")
    prediction_text.empty()