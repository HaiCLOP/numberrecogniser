import torch
import numpy as np
import base64
import io
from flask import Flask, render_template, request, jsonify
from PIL import Image
from model import DigitCNN  # Importing the architecture we built earlier

# --- CONFIGURATION ---
app = Flask(__name__)
DEVICE = torch.device("cpu") # CPU is fast enough for inference

# --- 1. LOAD THE TRAINED BRAIN ---
model = DigitCNN().to(DEVICE)
model_path = "digit_recognizer_model.pth"

try:
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval() # Set to evaluation mode (turns off Dropout)
    print(f">> SYSTEM: Model '{model_path}' loaded successfully.")
except FileNotFoundError:
    print(f">> SYSTEM CRITICAL: '{model_path}' not found.")
    print(">> ACTION: Please run 'main.py' first to train the model.")

# --- 2. HELPER FUNCTIONS ---

def process_image(base64_string):
    """
    Converts the raw Base64 string from the browser into a 
    PyTorch Tensor formatted for the Neural Network.
    """
    # Remove the "data:image/png;base64," header
    if "," in base64_string:
        _, encoded = base64_string.split(",", 1)
    else:
        encoded = base64_string
        
    binary_data = base64.b64decode(encoded)
    
    # Open image, convert to Grayscale (L), and Resize to 28x28
    image = Image.open(io.BytesIO(binary_data)).convert("L")
    image = image.resize((28, 28))
    
    # Convert to Numpy Array and Normalize (0 to 1)
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Create Tensor: (Batch_Size, Channels, Height, Width) -> (1, 1, 28, 28)
    input_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return input_tensor

def feature_map_to_base64(tensor):
    """
    Converts a raw feature map tensor into a viewable Base64 image
    so we can show it on the website.
    """
    # Move to CPU and convert to Numpy
    img_np = tensor.squeeze().detach().cpu().numpy()
    
    # Normalize values to 0-255 for display
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-5) * 255
    img_np = img_np.astype(np.uint8)
    
    # Convert to Pillow Image and upscale (so it's not tiny on screen)
    img = Image.fromarray(img_np)
    img = img.resize((64, 64), resample=Image.NEAREST)
    
    # Save to buffer and encode
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode('utf-8')

# --- 3. WEB ROUTES ---

@app.route("/")
def index():
    # Serves the HTML file
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # 1. Receive Data
    data = request.get_json()
    image_data = data['image']
    
    try:
        # 2. Preprocess
        input_tensor = process_image(image_data)
        
        with torch.no_grad():
            # 3. GET INTERNAL FEATURES (Layer 1 Visualization)
            # We pass the image *only* through the first block of the CNN
            feature_maps = model.features[0](input_tensor)
            feature_maps = torch.relu(feature_maps)
            
            # 4. GET FINAL PREDICTION
            output = model(input_tensor)
            
            # Calculate probabilities (Softmax)
            probabilities = torch.nn.functional.softmax(output, dim=1)[0]
            prediction = torch.argmax(probabilities).item()
            
            # 5. Prepare Response Data
            
            # Convert top 8 feature maps to images for the UI
            visualizations = []
            for i in range(8):
                visualizations.append(feature_map_to_base64(feature_maps[0][i]))

            # Convert probabilities to a Python list
            probs_list = (probabilities * 100).tolist()

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "probabilities": probs_list,
            "visualizations": visualizations
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)