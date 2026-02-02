import streamlit as st
import tensorflow as tf
import numpy as np
#streamlit run "C:\Users\kalya\Downloads\plant disease detection system\CSP Alpha Web application.py"

# Tensorflow Model Prediction
def model_prediction(test_image):
    model = tf.keras.models.load_model("C:\\Users\\kalya\\Downloads\\plant disease detection system\\trained_plant_disease_model.keras")
    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128, 128))
    
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])  # Convert single image to batch
    predictions = model.predict(input_arr)[0]

    max_index = np.argmax(predictions)
    confidence = predictions[max_index]
    return max_index, confidence, predictions

# Suggestions for each disease
disease_suggestions = {
    'Apple___Apple_scab': "Apply fungicides and remove infected leaves to control Apple Scab.",
    'Apple___Black_rot': "Prune infected branches and apply fungicide sprays.",
    'Apple___Cedar_apple_rust': "Remove nearby juniper plants to prevent re-infection and use resistant apple varieties.",
    'Apple___healthy': "The apple tree is healthy. No action needed.",
    'Blueberry___healthy': "The blueberry plant is healthy. No action needed.",
    'Cherry_(including_sour)___Powdery_mildew': "Use fungicides and ensure proper air circulation around the plant.",
    'Cherry_(including_sour)___healthy': "The cherry plant is healthy. No action needed.",
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': "Use resistant hybrids and apply foliar fungicides.",
    'Corn_(maize)___Common_rust_': "Rotate crops and use resistant corn varieties.",
    'Corn_(maize)___Northern_Leaf_Blight': "Apply fungicides and use resistant hybrids.",
    'Corn_(maize)___healthy': "The corn plant is healthy. No action needed.",
    'Grape___Black_rot': "Remove mummified berries and apply fungicide treatments.",
    'Grape___Esca_(Black_Measles)': "Prune infected vines and remove diseased plant parts.",
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': "Use fungicides and improve air circulation.",
    'Grape___healthy': "The grape plant is healthy. No action needed.",
    'Orange___Haunglongbing_(Citrus_greening)': "Remove infected trees to prevent disease spread and monitor with regular inspections.",
    'Peach___Bacterial_spot': "Use copper-based bactericides and select disease-resistant varieties.",
    'Peach___healthy': "The peach plant is healthy. No action needed.",
    'Pepper,_bell___Bacterial_spot': "Use copper-based sprays and ensure good sanitation practices.",
    'Pepper,_bell___healthy': "The pepper plant is healthy. No action needed.",
    'Potato___Early_blight': "Use fungicides and rotate crops to reduce the risk of infection.",
    'Potato___Late_blight': "Apply fungicides and avoid overhead watering to limit spread.",
    'Potato___healthy': "The potato plant is healthy. No action needed.",
    'Raspberry___healthy': "The raspberry plant is healthy. No action needed.",
    'Soybean___healthy': "The soybean plant is healthy. No action needed.",
    'Squash___Powdery_mildew': "Apply sulfur-based fungicides and ensure good air circulation.",
    'Strawberry___Leaf_scorch': "Remove affected leaves and use fungicides to control spread.",
    'Strawberry___healthy': "The strawberry plant is healthy. No action needed.",
    'Tomato___Bacterial_spot': "Use copper sprays and practice crop rotation.",
    'Tomato___Early_blight': "Apply fungicides and use crop rotation strategies.",
    'Tomato___Late_blight': "Use fungicides and avoid excess moisture on leaves.",
    'Tomato___Leaf_Mold': "Increase air circulation and use fungicides as needed.",
    'Tomato___Septoria_leaf_spot': "Prune infected leaves and apply fungicide sprays.",
    'Tomato___Spider_mites Two-spotted_spider_mite': "Use insecticidal soap and maintain humidity to control spider mites.",
    'Tomato___Target_Spot': "Apply fungicides and ensure good air circulation around plants.",
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': "Use insect-resistant varieties and control whitefly populations.",
    'Tomato___Tomato_mosaic_virus': "Remove infected plants and disinfect tools after handling.",
    'Tomato___healthy': "The tomato plant is healthy. No action needed."
}

# Sidebar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page", ["Home", "About", "Disease Recognition"])

# Main Page
if app_mode == "Home":
    st.header("PLANT DISEASE RECOGNITION SYSTEM")
    image_path = "C:\\Users\\kalya\\Downloads\\plant disease detection system\\Home_page.jpg"
    st.image(image_path, use_column_width=True)
    st.markdown("""
    Welcome to the Plant Disease Recognition System! 🌿🔍
    Our mission is to help in identifying plant diseases efficiently. Upload an image of a plant, and our system will analyze it to detect any signs of diseases. Together, let's protect our crops and ensure a healthier harvest!

    ### How It Works
    1. **Upload Image:** Go to the **Disease Recognition** page and upload an image of a plant with suspected diseases.
    2. **Analysis:** Our system will process the image using advanced algorithms to identify potential diseases.
    3. **Results:** View the results and recommendations for further action.

    ### Why Choose Us?
    - **Accuracy:** Our system utilizes state-of-the-art machine learning techniques for accurate disease detection.
    - **User-Friendly:** Simple and intuitive interface for seamless user experience.
    - **Fast and Efficient:** Receive results in seconds, allowing for quick decision-making.

    ### Get Started
    Click on the **Disease Recognition** page in the sidebar to upload an image and experience the power of our Plant Disease Recognition System!

    ### About Us
    Learn more about the project, our team, and our goals on the **About** page
    """)

elif app_mode == "About":
    st.header("About")
    st.markdown("""
      
                This dataset is recreated using offline augmentation from the original dataset.The original dataset can be found on this github repo.
                This dataset consists of about 87K rgb images of healthy and diseased crop leaves which is categorized into 38 different classes.The total dataset is divided into 80/20 ratio of training and validation set preserving the directory structure.
                A new directory containing 33 test images is created later for prediction purpose.
                1. train (70295 images)
                2. test (105 images)
                3. validation (17572 images)
              """)

elif app_mode == "About":
    st.header("About")
    st.markdown("""
    #### About Dataset
    ...
    """)

elif app_mode == "Disease Recognition":
    st.header("Disease Recognition")
    test_image = st.file_uploader("Choose an Image:")
    if st.button("Show Image"):
        st.image(test_image, use_column_width=True)

    # Predict button
    if st.button("Predict"):
        st.balloons()
        st.write("Our Prediction")
        
        # Get prediction and confidence array
        result_index, confidence, predictions = model_prediction(test_image)
        
        # Confidence and entropy thresholds
        confidence_threshold = 0.7  # Main confidence threshold for a single class
        entropy_threshold = 1.5  # Optional threshold to detect "spread out" probabilities
        
        # Calculate entropy of predictions to detect invalid images
        entropy = -np.sum(predictions * np.log(predictions + 1e-10))
        
        class_name = list(disease_suggestions.keys())
        
        # Check confidence and entropy to validate prediction
        if confidence >= confidence_threshold and entropy < entropy_threshold:
            predicted_disease = class_name[result_index]
            # Display Prediction and Suggestion
            st.success(f"Model is predicting it's a {predicted_disease}")
            st.info(f"Suggested action: {disease_suggestions[predicted_disease]}")
        else:
            st.error("Invalid image: Unable to recognize a known plant disease. Please try another image.")