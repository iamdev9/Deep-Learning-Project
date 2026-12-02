from flask import Flask, render_template, request, url_for
import numpy as np  
from tensorflow.keras.preprocessing import image
from model import build_mri_model, load_model_weights, CLASS_NAMES
from gradcam import make_gradcam_heatmap, save_and_display_gradcam
import os
import tensorflow as tf

UPLOAD_FOLDER = 'static/uploads'
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

print("--- Building Model... ---")
model_structure = build_mri_model()
model = None
if model_structure:
    model = load_model_weights(model_structure, "model_demo.keras")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = ""
    heatmap_url = None
    original_img_url = None
    probs = None 

    if request.method == "POST":
        if 'file' not in request.files:
            return render_template("index.html", prediction="No file uploaded")
        
        file = request.files['file']
        if file.filename == "":
            return render_template("index.html", prediction="No file selected")

        if file:

            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            original_img_url = f"uploads/{filename}"

            img = image.load_img(filepath, target_size=(224, 224))
            x = image.img_to_array(img) / 255.0
            x = np.expand_dims(x, axis=0)

            preds = model.predict(x)[0]
            pred_index = np.argmax(preds)
            predicted_class = CLASS_NAMES[pred_index]
            confidence = float(preds[pred_index])
            
            probs = [float(p) for p in preds]
            prediction_text = f"Predicted: {predicted_class}"

            try:
                heatmap = make_gradcam_heatmap(x, model, 'block5_conv3')
                
                cam_filename = f"cam_{filename}"
                cam_path = os.path.join(app.config['UPLOAD_FOLDER'], cam_filename)
                
                save_and_display_gradcam(filepath, heatmap, cam_path)
                heatmap_url = f"uploads/{cam_filename}"
                
            except Exception as e:
                print(f"!!! Grad-CAM Error: {e}")


    return render_template("index.html", 
                           prediction=prediction_text, 
                           heatmap_url=heatmap_url,
                           original_img_url=original_img_url,
                           probs=probs,
                           class_names=CLASS_NAMES)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=8080)